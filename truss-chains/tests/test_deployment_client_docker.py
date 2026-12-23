from unittest.mock import patch

from truss_chains import private_types
from truss_chains.deployment import deployment_client


def test_local_docker_chainlet_is_published_on_all_interfaces(tmp_path):
    # Sibling chainlet containers call each other through `host.docker.internal`,
    # which on Linux is the docker bridge gateway, not the host's loopback.
    options = private_types.PushOptionsLocalDocker(
        chain_name="chain", only_generate_trusses=False
    )
    with (
        patch.object(deployment_client.truss_handle, "TrussHandle") as handle_cls,
        patch.object(deployment_client.truss_handle, "get_docker_urls"),
    ):
        deployment_client._push_service_docker(tmp_path, "Chainlet", options)

    docker_run = handle_cls.return_value.docker_run
    docker_run.assert_called_once()
    assert docker_run.call_args.kwargs["host_ip"] == "0.0.0.0"
