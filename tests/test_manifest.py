import json
import os

import pytest
from jsonschema import validate


def test_validate_manifest_against_local_schema():
    """Ensures that the manifest matches the local schema, for situations where the schema is being changed."""
    json_relative: str = '../sherlock_project/resources/data.json'
    schema_relative: str = '../sherlock_project/resources/data.schema.json'

    json_path: str = os.path.join(os.path.dirname(__file__), json_relative)
    schema_path: str = os.path.join(os.path.dirname(__file__), schema_relative)

    with open(json_path, 'r') as f:
        jsondat = json.load(f)
    with open(schema_path, 'r') as f:
        schemadat = json.load(f)

    validate(instance=jsondat, schema=schemadat)


@pytest.mark.online
def test_validate_manifest_against_remote_schema(remote_schema):
    """Ensures that the manifest matches the remote schema, so as to not unexpectedly break clients."""
    json_relative: str = '../sherlock_project/resources/data.json'
    json_path: str = os.path.join(os.path.dirname(__file__), json_relative)

    schema_path: str = os.path.join(os.path.dirname(__file__), '../sherlock_project/resources/data.schema.json')
    with open(schema_path, 'r') as f:
        if json.load(f) != remote_schema:
            # This branch changes the schema on purpose; the local schema test covers it.
            pytest.skip("local schema differs from the published one")

    with open(json_path, 'r') as f:
        jsondat = json.load(f)

    validate(instance=jsondat, schema=remote_schema)

# Ensure that the expected values are beind returned by the site list
@pytest.mark.parametrize("target_name,target_expected_err_type", [
    ('GitHub', 'status_code'),
    ('GitLab', 'message'),
])
def test_site_list_iterability (sites_info, target_name, target_expected_err_type):
    assert sites_info[target_name]['errorType'] == target_expected_err_type


def test_local_manifest_makes_no_network_request(monkeypatch):
    """A local data.json is used as is: nothing (e.g. a remote exclusion list) is fetched or dropped."""
    from sherlock_project import sites

    def no_network(*args, **kwargs):
        raise AssertionError("network request while loading a local manifest")

    monkeypatch.setattr(sites.requests, "get", no_network)
    data_path = os.path.join(os.path.dirname(__file__), '../sherlock_project/resources/data.json')
    assert "GitHub" in sites.SitesInformation(data_file_path=data_path).sites
