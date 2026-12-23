from types import SimpleNamespace

import pytest
from python_on_whales import docker

from truss.util.docker import (
    get_urls_from_container,
    is_published_only_on,
    port_publish_spec,
)


@pytest.fixture
def docker_container():
    container = docker.container.create("nginx", publish=[[19051, 19051]])
    try:
        container.start()
        yield container
    finally:
        container.stop()


@pytest.mark.integration
def test_get_urls_from_container(docker_container):
    resp = get_urls_from_container(docker_container)
    assert resp == {19051: ["http://0.0.0.0:19051", "http://:::19051"]}


@pytest.mark.parametrize(
    "host_ip,host_port,want",
    [
        ("127.0.0.1", 8080, "127.0.0.1:8080:8090"),
        ("0.0.0.0", 9000, "0.0.0.0:9000:8090"),
        # No host port: docker picks a free one, still on the given address.
        ("127.0.0.1", None, "127.0.0.1::8090"),
    ],
)
def test_port_publish_spec_binds_host_address(host_ip, host_port, want):
    host, container_port = port_publish_spec(host_ip, host_port, container_port=8090)
    # python_on_whales joins the two parts with a colon into docker's `-p` value.
    assert f"{host}:{container_port}" == want


@pytest.mark.parametrize(
    "host_ip", ["", "localhost", "::1", "127.0.0.1:8080", "0.0.0.0/0", " 127.0.0.1"]
)
def test_port_publish_spec_rejects_anything_but_an_ipv4_address(host_ip):
    with pytest.raises(ValueError, match="IPv4"):
        port_publish_spec(host_ip, 8080, container_port=8080)


@pytest.mark.parametrize("host_ip", [2130706433, b"\x7f\x00\x00\x01", None])
def test_port_publish_spec_rejects_a_host_that_is_not_a_string(host_ip):
    # `ipaddress` reads an int or four bytes as an address; docker's `-p` does not.
    with pytest.raises(ValueError, match="IPv4"):
        port_publish_spec(host_ip, 8080, container_port=8080)


def _container_publishing(ports):
    return SimpleNamespace(network_settings=SimpleNamespace(ports=ports))


LOOPBACK_ONLY = {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8080"}]}
# What docker reports for `-p 8080:8080`.
ALL_INTERFACES = {
    "8080/tcp": [
        {"HostIp": "0.0.0.0", "HostPort": "8080"},
        {"HostIp": "::", "HostPort": "8080"},
    ]
}
ALL_IPV4_INTERFACES = {"8080/tcp": [{"HostIp": "0.0.0.0", "HostPort": "8080"}]}
LOOPBACK_AND_ALL_IPV4_INTERFACES = {
    "8080/tcp": [
        {"HostIp": "127.0.0.1", "HostPort": "8080"},
        {"HostIp": "0.0.0.0", "HostPort": "8081"},
    ]
}


@pytest.mark.parametrize(
    "ports,host_ip,want",
    [
        (LOOPBACK_ONLY, "127.0.0.1", True),
        (ALL_INTERFACES, "127.0.0.1", False),
        (ALL_IPV4_INTERFACES, "127.0.0.1", False),
        (ALL_IPV4_INTERFACES, "0.0.0.0", True),
        (LOOPBACK_ONLY, "0.0.0.0", False),
        # Published on the requested address and on another one as well.
        (ALL_INTERFACES, "0.0.0.0", False),
        (LOOPBACK_AND_ALL_IPV4_INTERFACES, "127.0.0.1", False),
        (LOOPBACK_AND_ALL_IPV4_INTERFACES, "0.0.0.0", False),
        # Exposed by the image, but not published.
        ({"8080/tcp": None}, "127.0.0.1", False),
        ({}, "127.0.0.1", False),
        (None, "127.0.0.1", False),
    ],
)
def test_is_published_only_on(ports, host_ip, want):
    container = _container_publishing(ports)
    assert is_published_only_on(container, 8080, host_ip) is want
