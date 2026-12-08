use base64::{engine::general_purpose, Engine as _};
use futures_util::TryStreamExt;
use numpy::PyArray1;
use pyo3::exceptions::PyException;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyString};
use std::collections::HashMap;
use std::future::Future;
use std::process::{Output, Stdio};
use std::time::{Duration, Instant};
use tempfile::NamedTempFile;
use tokio::io::{self, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::oneshot;

const MAX_AUDIO_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_AUDIO_BASE64_LEN: usize = MAX_AUDIO_INPUT_BYTES.div_ceil(3) * 4;
const MAX_AUDIO_OUTPUT_BYTES: u64 = 256 * 1024 * 1024;
const MAX_FFMPEG_STDERR_BYTES: u64 = 64 * 1024;

enum AudioInput {
    Bytes(Vec<u8>),
    Stream(reqwest::Response),
}

#[derive(Clone)]
pub struct AudioProcessorConfig {
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
    pub use_dynamic_normalization: Option<bool>,
    pub format: String,
    pub codec: Option<String>,
    pub raw_ffmpeg_args: Vec<String>,
}

impl Default for AudioProcessorConfig {
    fn default() -> Self {
        Self {
            sample_rate: None,
            channels: None,
            use_dynamic_normalization: None,
            format: "f32le".to_string(),
            codec: None,
            raw_ffmpeg_args: Vec::new(),
        }
    }
}

impl AudioProcessorConfig {
    pub fn new() -> Self {
        Self::default()
    }
}

#[pyclass]
#[derive(Clone)]
pub struct AudioConfig {
    #[pyo3(get, set)]
    pub sample_rate: Option<u32>,
    #[pyo3(get, set)]
    pub channels: Option<u32>,
    #[pyo3(get, set)]
    pub use_dynamic_normalization: Option<bool>,
    #[pyo3(get, set)]
    pub format: String,
    #[pyo3(get, set)]
    pub codec: Option<String>,
    #[pyo3(get, set)]
    pub raw_ffmpeg_args: Option<Vec<String>>,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: None,
            channels: None,
            use_dynamic_normalization: None,
            format: "f32le".to_string(),
            codec: None,
            raw_ffmpeg_args: None,
        }
    }
}

#[pymethods]
impl AudioConfig {
    #[new]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_sample_rate(&self, sample_rate: u32) -> Self {
        let mut new_config = self.clone();
        new_config.sample_rate = Some(sample_rate);
        new_config
    }

    pub fn with_channels(&self, channels: u32) -> Self {
        let mut new_config = self.clone();
        new_config.channels = Some(channels);
        new_config
    }

    pub fn with_use_dynamic_normalization(&self, use_dynamic_normalization: bool) -> Self {
        let mut new_config = self.clone();
        new_config.use_dynamic_normalization = Some(use_dynamic_normalization);
        new_config
    }

    pub fn with_format(&self, format: String) -> Self {
        let mut new_config = self.clone();
        new_config.format = format;
        new_config
    }

    pub fn with_codec(&self, codec: String) -> Self {
        let mut new_config = self.clone();
        new_config.codec = Some(codec);
        new_config
    }

    pub fn with_raw_ffmpeg_args(&self, args: Vec<String>) -> Self {
        let mut new_config = self.clone();
        new_config.raw_ffmpeg_args = Some(args);
        new_config
    }
}

impl AudioConfig {
    pub fn build(&self) -> AudioProcessorConfig {
        AudioProcessorConfig {
            sample_rate: self.sample_rate,
            channels: self.channels,
            use_dynamic_normalization: self.use_dynamic_normalization,
            format: self.format.clone(),
            codec: self.codec.clone(),
            raw_ffmpeg_args: self.raw_ffmpeg_args.clone().unwrap_or_default(),
        }
    }
}

#[pyclass]
#[derive(Clone, Default)]
pub struct Headers {
    #[pyo3(get, set)]
    pub headers: HashMap<String, String>,
}

#[pymethods]
impl Headers {
    #[new]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&self, key: String, value: String) -> Self {
        let mut new_headers = self.clone();
        new_headers.headers.insert(key, value);
        new_headers
    }
}

impl Headers {
    pub fn build(&self) -> HashMap<String, String> {
        self.headers.clone()
    }
}

#[pyclass]
#[derive(Clone, Default)]
pub struct TimingInfo {
    #[pyo3(get, set)]
    pub total_us: f64,
    #[pyo3(get, set)]
    pub download_us: f64,
    #[pyo3(get, set)]
    pub processing_us: f64,
}

#[pymethods]
impl TimingInfo {
    #[new]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn __repr__(&self) -> String {
        format!(
            "TimingInfo(total={:.0}µs, download={:.0}µs, processing={:.0}µs)",
            self.total_us, self.download_us, self.processing_us
        )
    }

    pub fn __str__(&self) -> String {
        self.__repr__()
    }
}

fn check_input_size(size: usize) -> Result<(), String> {
    if size > MAX_AUDIO_INPUT_BYTES {
        return Err(format!("Audio input exceeds {MAX_AUDIO_INPUT_BYTES} bytes"));
    }
    Ok(())
}

fn extract_audio_bytes(value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(bytes) = value.downcast::<PyBytes>() {
        let bytes = bytes.as_bytes();
        check_input_size(bytes.len()).map_err(PyException::new_err)?;
        return Ok(bytes.to_vec());
    }

    // Match PyO3's Vec extraction for non-sequences and strings.
    // SAFETY: value owns a live Python object and is bound to the interpreter.
    if value.is_instance_of::<PyString>() || unsafe { ffi::PySequence_Check(value.as_ptr()) } == 0 {
        return value.extract();
    }
    let len = value.len().unwrap_or_default();
    check_input_size(len).map_err(PyException::new_err)?;
    let mut bytes = Vec::with_capacity(len);
    for item in value.try_iter()? {
        check_input_size(bytes.len() + 1).map_err(PyException::new_err)?;
        bytes.push(item?.extract()?);
    }
    Ok(bytes)
}

fn extract_audio_base64(value: &Bound<'_, PyAny>) -> PyResult<PyBackedBytes> {
    let encoded = value.downcast::<PyString>()?;
    // SAFETY: encoded is a live Python string bound to the interpreter.
    let len = unsafe { ffi::PyUnicode_GetLength(encoded.as_ptr()) };
    if len < 0 {
        return Err(PyErr::fetch(encoded.py()));
    }
    if len as usize > MAX_AUDIO_BASE64_LEN {
        return Err(PyException::new_err(format!(
            "Audio input exceeds {MAX_AUDIO_INPUT_BYTES} bytes"
        )));
    }
    // SAFETY: encoded is a live Python string and the function returns a new bytes reference.
    let bytes = unsafe {
        Bound::from_owned_ptr_or_err(encoded.py(), ffi::PyUnicode_AsASCIIString(encoded.as_ptr()))
    }
    .map_err(|e| PyException::new_err(format!("Base64 decode failed: {e}")))?;
    Ok(PyBackedBytes::from(bytes.downcast_into::<PyBytes>()?))
}

fn decode_base64(encoded: &[u8]) -> Result<Vec<u8>, String> {
    // Padded base64 uses four characters for each group of up to three bytes.
    if encoded.len() > MAX_AUDIO_BASE64_LEN {
        return Err(format!("Audio input exceeds {MAX_AUDIO_INPUT_BYTES} bytes"));
    }
    general_purpose::STANDARD
        .decode(encoded)
        .map_err(|e| format!("Base64 decode failed: {}", e))
}

struct ProcessedAudio {
    samples: Vec<f32>,
    timing: TimingInfo,
}

async fn process_audio(
    input: AudioInput,
    config: &AudioProcessorConfig,
) -> Result<ProcessedAudio, String> {
    let start = Instant::now();

    if let AudioInput::Bytes(bytes) = &input {
        check_input_size(bytes.len())?;
    }

    let temp_file = tokio::task::spawn_blocking(NamedTempFile::new)
        .await
        .map_err(|e| format!("Task join failed: {e}"))?
        .map_err(|e| format!("Failed to create temp file: {e}"))?;
    let (file, temp_path) = temp_file.into_parts();
    let mut file = tokio::fs::File::from_std(file);

    match input {
        AudioInput::Stream(response) => {
            let mut stream = response.bytes_stream();
            let mut size = 0;
            while let Some(chunk) = stream
                .try_next()
                .await
                .map_err(|e| format!("Failed to read stream chunk: {}", e))?
            {
                size += chunk.len();
                check_input_size(size)?;
                file.write_all(&chunk)
                    .await
                    .map_err(|e| format!("Failed to write to file: {}", e))?;
            }
        }
        AudioInput::Bytes(bytes) => {
            file.write_all(&bytes)
                .await
                .map_err(|e| format!("Failed to write to file: {}", e))?;
        }
    }
    file.flush()
        .await
        .map_err(|e| format!("Failed to flush file: {}", e))?;
    drop(file);

    let config = config.clone();
    // The decoder task owns the input until ffmpeg exits, even if its caller is dropped.
    let (_cancel_on_drop, cancelled) = oneshot::channel();
    let (samples, processing_us) = tokio::spawn(async move {
        let processing_start = Instant::now();

        let mut ffmpeg_cmd = Command::new("ffmpeg");
        ffmpeg_cmd.arg("-i").arg(temp_path.as_os_str());
        ffmpeg_cmd.arg("-f").arg(&config.format);

        if let Some(codec) = &config.codec {
            ffmpeg_cmd.arg("-acodec").arg(codec);
        }

        if let Some(channels) = config.channels {
            ffmpeg_cmd.arg("-ac").arg(channels.to_string());
        }

        if let Some(sample_rate) = config.sample_rate {
            ffmpeg_cmd.arg("-ar").arg(sample_rate.to_string());
        }

        if config.use_dynamic_normalization.unwrap_or(false) {
            ffmpeg_cmd.args(["-af", "dynaudnorm"]);
        }

        for arg in &config.raw_ffmpeg_args {
            ffmpeg_cmd.arg(arg);
        }

        ffmpeg_cmd.arg("-y").arg("-");

        let output = run_ffmpeg(&mut ffmpeg_cmd, cancelled)
            .await
            .map_err(|e| format!("ffmpeg execution failed: {e}"))?;
        drop(temp_path);

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            eprintln!("ffmpeg command: {:?}", ffmpeg_cmd);
            return Err(format!("ffmpeg command line execution failed: {}", stderr));
        }

        let audio_data = output.stdout;
        let samples = tokio::task::spawn_blocking(move || {
            audio_data
                .chunks(4)
                .map(|chunk: &[u8]| {
                    let bytes: [u8; 4] = chunk.try_into().unwrap_or([0, 0, 0, 0]);
                    f32::from_le_bytes(bytes)
                })
                .collect()
        })
        .await
        .map_err(|e| format!("Sample conversion task join failed: {e}"))?;

        let processing_us = processing_start.elapsed().as_secs_f64() * 1_000_000.0;
        Ok::<(Vec<f32>, f64), String>((samples, processing_us))
    })
    .await
    .map_err(|e| format!("Task join failed: {}", e))??;

    let total_us = start.elapsed().as_secs_f64() * 1_000_000.0;

    Ok(ProcessedAudio {
        samples,
        timing: TimingInfo {
            total_us,
            download_us: 0.0,
            processing_us,
        },
    })
}

async fn run_ffmpeg(cmd: &mut Command, cancelled: oneshot::Receiver<()>) -> io::Result<Output> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let mut stdout = child.stdout.take().expect("ffmpeg stdout is piped");
    let mut stderr = child.stderr.take().expect("ffmpeg stderr is piped");
    let result = tokio::select! {
        _ = cancelled => Err(io::Error::new(io::ErrorKind::Interrupted, "Audio processing cancelled")),
        result = async {
            let mut audio = Vec::new();
            let mut diagnostics = Vec::new();
            let read_audio = async {
                (&mut stdout).take(MAX_AUDIO_OUTPUT_BYTES).read_to_end(&mut audio).await?;
                if stdout.read(&mut [0]).await? != 0 {
                    return Err(io::Error::other(format!("Audio output exceeds {MAX_AUDIO_OUTPUT_BYTES} bytes")));
                }
                Ok(())
            };
            let read_diagnostics = async {
                (&mut stderr).take(MAX_FFMPEG_STDERR_BYTES).read_to_end(&mut diagnostics).await?;
                io::copy(&mut stderr, &mut io::sink()).await?;
                Ok(())
            };
            let (status, (), ()) = tokio::try_join!(child.wait(), read_audio, read_diagnostics)?;
            Ok(Output { status, stdout: audio, stderr: diagnostics })
        } => result,
    };
    if result.is_err() {
        child.kill().await?;
    }
    result
}

fn audio_future_into_py(
    py: Python<'_>,
    timeout_secs: u64,
    future: impl Future<Output = PyResult<PyObject>> + Send + 'static,
) -> PyResult<Bound<'_, PyAny>> {
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        tokio::time::timeout(Duration::from_secs(timeout_secs), future)
            .await
            .map_err(|_| {
                PyException::new_err(format!("Audio processing timed out after {timeout_secs}s"))
            })?
    })
}

/// Audio calls allow up to 64 MiB of input and 256 MiB of decoder output.
/// The timeout covers the audio download and decoding together.
#[pyclass]
pub struct MultimodalProcessor {
    #[pyo3(get, set)]
    pub timeout_secs: u64,
    async_client: reqwest::Client,
}

#[pymethods]
impl MultimodalProcessor {
    #[new]
    #[pyo3(signature = (timeout_secs=60))]
    pub fn new(timeout_secs: u64) -> Self {
        Self {
            timeout_secs,
            async_client: reqwest::Client::new(),
        }
    }

    #[pyo3(signature = (url, audio_config, /, headers=None))]
    pub fn process_audio_from_url<'py>(
        &self,
        py: Python<'py>,
        url: String,
        audio_config: Bound<'_, AudioConfig>,
        headers: Option<Bound<'_, Headers>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let config = audio_config.borrow().build();

        let headers_map: Option<HashMap<String, String>> =
            headers.map(|headers_obj| headers_obj.borrow().build());

        let async_client = self.async_client.clone();

        let future = async move {
            let download_start = Instant::now();

            let mut request = async_client.get(&url);

            if let Some(ref hdrs) = headers_map {
                for (key, value) in hdrs {
                    request = request.header(key, value);
                }
            }

            let response = request
                .send()
                .await
                .map_err(|e| PyException::new_err(format!("Download failed: {}", e)))?;

            let response = response
                .error_for_status()
                .map_err(|e| PyException::new_err(format!("HTTP error: {}", e)))?;

            let download_us = download_start.elapsed().as_secs_f64() * 1_000_000.0;

            let processed = process_audio(AudioInput::Stream(response), &config)
                .await
                .map_err(|e| PyException::new_err(e))?;

            let timing = TimingInfo {
                total_us: processed.timing.total_us + download_us,
                download_us,
                processing_us: processed.timing.processing_us,
            };

            Python::with_gil(|py| {
                let numpy_array = PyArray1::from_vec(py, processed.samples);
                let timing_py = Py::new(py, timing)?;
                #[allow(deprecated)]
                let numpy_obj = numpy_array.into_py(py);
                #[allow(deprecated)]
                let timing_obj = timing_py.into_py(py);
                let tuple = (numpy_obj, timing_obj).into_pyobject(py)?;
                #[allow(deprecated)]
                Ok::<PyObject, PyErr>(tuple.into_py(py))
            })
        };

        audio_future_into_py(py, self.timeout_secs, future)
    }

    #[pyo3(signature = (encoded, audio_config))]
    pub fn process_audio_from_base64<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_audio_base64)] encoded: PyBackedBytes,
        audio_config: Bound<'_, AudioConfig>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let config = audio_config.borrow().build();

        let future = async move {
            let audio_bytes = decode_base64(&encoded).map_err(|e| PyException::new_err(e))?;

            let processed = process_audio(AudioInput::Bytes(audio_bytes), &config)
                .await
                .map_err(|e| PyException::new_err(e))?;

            Python::with_gil(|py| {
                let numpy_array = PyArray1::from_vec(py, processed.samples);
                let timing_py = Py::new(py, processed.timing)?;
                #[allow(deprecated)]
                let numpy_obj = numpy_array.into_py(py);
                #[allow(deprecated)]
                let timing_obj = timing_py.into_py(py);
                let tuple = (numpy_obj, timing_obj).into_pyobject(py)?;
                #[allow(deprecated)]
                Ok::<PyObject, PyErr>(tuple.into_py(py))
            })
        };

        audio_future_into_py(py, self.timeout_secs, future)
    }

    #[pyo3(signature = (audio_bytes, audio_config))]
    pub fn process_audio_from_bytes<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_audio_bytes)] audio_bytes: Vec<u8>,
        audio_config: Bound<'_, AudioConfig>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let config = audio_config.borrow().build();

        let future = async move {
            let processed = process_audio(AudioInput::Bytes(audio_bytes), &config)
                .await
                .map_err(|e| PyException::new_err(e))?;

            Python::with_gil(|py| {
                let numpy_array = PyArray1::from_vec(py, processed.samples);
                let timing_py = Py::new(py, processed.timing)?;
                #[allow(deprecated)]
                let numpy_obj = numpy_array.into_py(py);
                #[allow(deprecated)]
                let timing_obj = timing_py.into_py(py);
                let tuple = (numpy_obj, timing_obj).into_pyobject(py)?;
                #[allow(deprecated)]
                Ok::<PyObject, PyErr>(tuple.into_py(py))
            })
        };

        audio_future_into_py(py, self.timeout_secs, future)
    }

    #[pyo3(signature = (url, /, headers=None))]
    pub fn download_bytes<'py>(
        &self,
        py: Python<'py>,
        url: String,
        headers: Option<Bound<'_, Headers>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let headers_map: Option<HashMap<String, String>> =
            headers.map(|headers_obj| headers_obj.borrow().build());

        let async_client = self.async_client.clone();

        let future = async move {
            let mut request = async_client.get(&url);

            if let Some(ref hdrs) = headers_map {
                for (key, value) in hdrs {
                    request = request.header(key, value);
                }
            }

            let response = request
                .send()
                .await
                .map_err(|e| PyException::new_err(format!("Download failed: {}", e)))?;

            let response = response
                .error_for_status()
                .map_err(|e| PyException::new_err(format!("HTTP error: {}", e)))?;

            let bytes = response
                .bytes()
                .await
                .map_err(|e| PyException::new_err(format!("Failed to read bytes: {}", e)))?;

            Python::with_gil(|py| {
                let py_bytes = PyBytes::new(py, &bytes);
                Ok(py_bytes.unbind())
            })
        };

        pyo3_async_runtimes::tokio::future_into_py(py, future)
    }

    #[pyo3(signature = (source_type, source_data, audio_config, /, headers=None))]
    pub fn process_audio<'py>(
        &self,
        py: Python<'py>,
        source_type: String,
        source_data: PyObject,
        audio_config: Bound<'_, AudioConfig>,
        headers: Option<Bound<'_, Headers>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match source_type.as_str() {
            "url" => {
                let url = source_data.extract::<String>(py)?;
                self.process_audio_from_url(py, url, audio_config.clone(), headers)
            }
            "base64" => {
                let encoded = extract_audio_base64(source_data.bind(py))?;
                self.process_audio_from_base64(py, encoded, audio_config.clone())
            }
            "bytes" => {
                let bytes = extract_audio_bytes(source_data.bind(py))?;
                self.process_audio_from_bytes(py, bytes, audio_config.clone())
            }
            _ => Err(PyException::new_err(format!(
                "Unknown source type: {}",
                source_type
            ))),
        }
    }
}
