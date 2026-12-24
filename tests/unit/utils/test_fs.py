"""Tests for utils/fs.py"""

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from pydantic import ValidationError

from krkn_ai.utils.fs import (
    preprocess_param_string,
    read_config_from_file,
    save_discovery,
    merge_components,
)
from krkn_ai.templates.generator import create_krkn_ai_template
from krkn_ai.models.cluster_components import (
    ClusterComponents,
    Container,
    Namespace,
    Pod,
    Node,
)


class TestParamParsing:
    def test_param_with_base64_value_does_not_crash(self):
        """base64 secrets with = should not crash"""
        p = "SECRET=aGVsbG8="
        key, value = p.split("=", 1)
        assert key == "SECRET"
        assert value == "aGVsbG8="

    def test_param_with_password_containing_equals(self):
        """passwords with = should not crash"""
        p = "DB_PASSWORD=pass=word123"
        key, value = p.split("=", 1)
        assert key == "DB_PASSWORD"
        assert value == "pass=word123"

    def test_normal_param_still_works(self):
        """normal params without = still work"""
        p = "KEY=value"
        key, value = p.split("=", 1)
        assert key == "KEY"
        assert value == "value"

    def test_param_without_equals_sign(self):
        """param without = should assign empty string as value"""
        p = "JUST_A_KEY"
        if "=" in p:
            key, value = p.split("=", 1)
        else:
            key, value = p, ""
        assert key == "JUST_A_KEY"
        assert value == ""


class TestPreprocessParamString:
    def test_prefix_collision_does_not_corrupt(self):
        """HOST must not shadow HOST_PORT regardless of dict ordering."""
        params = {"HOST": "app.cluster.local", "HOST_PORT": "8443"}
        result = preprocess_param_string("https://$HOST_PORT/api/$HOST/probe", params)
        assert result == "https://8443/api/app.cluster.local/probe"

    def test_prefix_collision_reverse_order(self):
        """Same test with HOST_PORT listed first in the dict."""
        params = {"HOST_PORT": "8443", "HOST": "app.cluster.local"}
        result = preprocess_param_string("https://$HOST_PORT/api/$HOST/probe", params)
        assert result == "https://8443/api/app.cluster.local/probe"

    def test_unresolved_param_left_unchanged(self):
        """A $TOKEN with no matching key should stay as-is."""
        params = {"HOST": "app.cluster.local"}
        result = preprocess_param_string("https://$HOST_PORT/api/$HOST/probe", params)
        assert result == "https://$HOST_PORT/api/app.cluster.local/probe"

    def test_simple_substitution(self):
        """Basic single-param replacement still works."""
        result = preprocess_param_string("http://$HOST/health", {"HOST": "myhost.com"})
        assert result == "http://myhost.com/health"

    def test_private_param_substitution(self):
        """Double-underscore private params are valid identifiers."""
        result = preprocess_param_string("Bearer $__TOKEN", {"__TOKEN": "secret"})
        assert result == "Bearer secret"

    def test_no_params_returns_unchanged(self):
        """Empty params dict leaves data unchanged."""
        result = preprocess_param_string("http://$HOST/health", {})
        assert result == "http://$HOST/health"


def _write_kubeconfig(directory):
    path = directory / "kubeconfig"
    path.touch()
    return str(path)


class TestReadConfigFromFileHeaders:
    def _write_config(self, path):
        config = {
            "kubeconfig_file_path": _write_kubeconfig(Path(path).parent),
            "fitness_function": {"query": "up"},
            "cluster_components": {"namespaces": [], "nodes": []},
            "health_checks": {
                "headers": {"Authorization": "Bearer $GLOBAL_TOKEN"},
                "applications": [
                    {
                        "name": "api",
                        "url": "http://localhost/health",
                        "headers": {"X-Tenant": "$TENANT_ID"},
                    }
                ],
            },
        }
        with open(path, "w") as f:
            yaml.dump(config, f)

    def test_headers_stay_as_templates_at_load_time(self, tmp_path):
        """Header values are not substituted at load — resolution happens at request time"""
        config_file = str(tmp_path / "config.yaml")
        self._write_config(config_file)
        config = read_config_from_file(
            config_file, param=["GLOBAL_TOKEN=mytoken", "TENANT_ID=acme"]
        )
        assert config.health_checks.headers["Authorization"] == "Bearer $GLOBAL_TOKEN"

    def test_endpoint_headers_stay_as_templates_at_load_time(self, tmp_path):
        """Per-endpoint header values are not substituted at load"""
        config_file = str(tmp_path / "config.yaml")
        self._write_config(config_file)
        config = read_config_from_file(
            config_file, param=["GLOBAL_TOKEN=mytoken", "TENANT_ID=acme"]
        )
        assert config.health_checks.applications[0].headers["X-Tenant"] == "$TENANT_ID"

    def test_url_param_substitution_applied_at_load_time(self, tmp_path):
        """URL $PARAM substitution happens at load time via -p flag"""
        config = {
            "kubeconfig_file_path": _write_kubeconfig(tmp_path),
            "fitness_function": {"query": "up"},
            "cluster_components": {"namespaces": [], "nodes": []},
            "health_checks": {
                "applications": [{"name": "api", "url": "http://$HOST/health"}]
            },
        }
        config_file = str(tmp_path / "config.yaml")
        with open(config_file, "w") as f:
            yaml.dump(config, f)
        result = read_config_from_file(config_file, param=["HOST=myhost.com"])
        assert (
            str(result.health_checks.applications[0].url) == "http://myhost.com/health"
        )

    def test_no_crash_when_headers_absent(self, tmp_path):
        """Test config without headers loads fine — guards on absent keys don't raise"""
        config = {
            "kubeconfig_file_path": _write_kubeconfig(tmp_path),
            "fitness_function": {"query": "up"},
            "cluster_components": {"namespaces": [], "nodes": []},
            "health_checks": {
                "applications": [{"name": "api", "url": "http://localhost/health"}]
            },
        }
        config_file = str(tmp_path / "config.yaml")
        with open(config_file, "w") as f:
            yaml.dump(config, f)
        result = read_config_from_file(config_file, param=["KEY=value"])
        assert result.health_checks.headers is None
        assert result.health_checks.applications[0].headers is None

    def test_partial_elastic_config_uses_defaults_with_params(self, tmp_path):
        """Partial elastic config should not fail before Pydantic applies defaults."""
        config = {
            "kubeconfig_file_path": _write_kubeconfig(tmp_path),
            "fitness_function": {"query": "up"},
            "cluster_components": {"namespaces": [], "nodes": []},
            "elastic": {"server": "https://$ES_HOST"},
        }
        config_file = str(tmp_path / "config.yaml")
        with open(config_file, "w") as f:
            yaml.dump(config, f)

        result = read_config_from_file(config_file, param=["ES_HOST=example.com"])

        assert str(result.elastic.server) == "https://example.com/"
        assert result.elastic.enable is False
        assert result.elastic.port == 9200
        assert result.elastic.verify_certs is True

    def test_read_config_merges_cli_params_with_defaults(self, tmp_path):
        """CLI parameter overrides should merge with default config file parameters, not erase them."""
        config = {
            "kubeconfig_file_path": _write_kubeconfig(tmp_path),
            "fitness_function": {"query": "up"},
            "cluster_components": {"namespaces": [], "nodes": []},
            "parameters": {
                "DEFAULT_TIMEOUT": "30",
                "TARGET_NAMESPACE": "benchmark",
            },
        }
        config_file = str(tmp_path / "config.yaml")
        with open(config_file, "w") as f:
            yaml.dump(config, f)

        # Override TARGET_NAMESPACE, add NEW_PARAM, keep DEFAULT_TIMEOUT
        result = read_config_from_file(
            config_file,
            param=["TARGET_NAMESPACE=prod", "NEW_PARAM=value"],
        )

        assert "DEFAULT_TIMEOUT" in result.parameters
        assert result.parameters["DEFAULT_TIMEOUT"].value == "30"

        assert "TARGET_NAMESPACE" in result.parameters
        assert result.parameters["TARGET_NAMESPACE"].value == "prod"  # Overridden

        assert "NEW_PARAM" in result.parameters
        assert result.parameters["NEW_PARAM"].value == "value"  # Added

    def test_elastic_null_values_are_not_stringified_with_params(self, tmp_path):
        """Explicit elastic nulls should remain null so validation catches them."""
        config = {
            "kubeconfig_file_path": _write_kubeconfig(tmp_path),
            "fitness_function": {"query": "up"},
            "cluster_components": {"namespaces": [], "nodes": []},
            "elastic": {
                "server": "https://$ES_HOST",
                "username": None,
            },
        }
        config_file = str(tmp_path / "config.yaml")
        with open(config_file, "w") as f:
            yaml.dump(config, f)

        with pytest.raises(ValidationError):
            read_config_from_file(config_file, param=["ES_HOST=example.com"])

    def _write_param_config(self, path, parameters, health_checks=None):
        config = {
            "kubeconfig_file_path": _write_kubeconfig(Path(path).parent),
            "fitness_function": {"query": "up"},
            "cluster_components": {"namespaces": [], "nodes": []},
            "parameters": parameters,
            "health_checks": health_checks
            if health_checks is not None
            else {"applications": [{"name": "app", "url": "http://$HOST/health"}]},
        }
        with open(path, "w") as f:
            yaml.dump(config, f)

    def test_config_file_parameters_apply_without_cli_params(self, tmp_path):
        """Parameters defined in the config file work when no -p flag is passed."""
        config_file = str(tmp_path / "config.yaml")
        self._write_param_config(config_file, {"HOST": "example.com"})

        result = read_config_from_file(config_file)

        assert result.parameters["HOST"].value == "example.com"
        assert str(result.health_checks.applications[0].url).startswith(
            "http://example.com/health"
        )

    def test_structured_config_file_parameters_keep_value_with_cli_params(
        self, tmp_path
    ):
        """A {value, is_private} parameter entry is not stringified when -p is used."""
        config_file = str(tmp_path / "config.yaml")
        self._write_param_config(
            config_file, {"HOST": {"value": "example.com", "is_private": True}}
        )

        result = read_config_from_file(config_file, param=["OTHER=1"])

        assert result.parameters["HOST"].value == "example.com"
        assert result.parameters["HOST"].is_private is True
        assert str(result.health_checks.applications[0].url).startswith(
            "http://example.com/health"
        )

    def test_null_health_checks_with_file_parameters_is_a_validation_error(
        self, tmp_path
    ):
        """health_checks: null still fails validation cleanly, not with AttributeError."""
        config_file = str(tmp_path / "config.yaml")
        config = {
            "kubeconfig_file_path": _write_kubeconfig(tmp_path),
            "fitness_function": {"query": "up"},
            "cluster_components": {"namespaces": [], "nodes": []},
            "parameters": {"HOST": "example.com"},
            "health_checks": None,
        }
        with open(config_file, "w") as f:
            yaml.dump(config, f)

        with pytest.raises(ValidationError):
            read_config_from_file(config_file)

    def test_structured_config_file_parameter_without_cli_params(self, tmp_path):
        """A {value, is_private: false} entry resolves in the URL and stays public."""
        config_file = str(tmp_path / "config.yaml")
        self._write_param_config(
            config_file, {"HOST": {"value": "example.com", "is_private": False}}
        )

        result = read_config_from_file(config_file)

        assert result.parameters["HOST"].is_private is False
        assert str(result.health_checks.applications[0].url).startswith(
            "http://example.com/health"
        )

    @pytest.mark.parametrize(
        "token", ["s3cr3t", {"value": "s3cr3t"}], ids=["plain", "structured"]
    )
    @pytest.mark.parametrize("cli", [None, ["OTHER=1"]], ids=["no_cli", "cli"])
    def test_double_underscore_file_parameter_stays_private(self, tmp_path, token, cli):
        """A __ key from the config file is private in both forms, with or without -p."""
        config_file = str(tmp_path / "config.yaml")
        self._write_param_config(config_file, {"HOST": "example.com", "__TOKEN": token})

        result = read_config_from_file(config_file, param=cli)

        assert result.parameters["__TOKEN"].is_private is True
        assert result.model_dump(mode="json")["parameters"]["__TOKEN"] == "***"

    @pytest.mark.parametrize("cli", [None, ["OTHER=1"]], ids=["no_cli", "cli"])
    def test_config_file_parameter_without_value_is_rejected(self, tmp_path, cli):
        """A parameter left blank in the config file fails with its name, not as 'None'."""
        config_file = str(tmp_path / "config.yaml")
        self._write_param_config(config_file, {"HOST": None})

        with pytest.raises(ValueError, match="HOST"):
            read_config_from_file(config_file, param=cli)

    @pytest.mark.parametrize(
        "default",
        [None, {"value": None}, {"is_private": False}],
        ids=["null", "structured_null", "structured_missing_value"],
    )
    def test_cli_parameter_overrides_invalid_file_value(self, tmp_path, default):
        config_file = str(tmp_path / "config.yaml")
        self._write_param_config(config_file, {"HOST": default})

        result = read_config_from_file(config_file, param=["HOST=example.com"])

        assert result.parameters["HOST"].value == "example.com"
        assert (
            str(result.health_checks.applications[0].url) == "http://example.com/health"
        )

    @pytest.mark.parametrize(
        "key, is_private, expected_private",
        [
            ("TOKEN", True, True),
            ("TOKEN", False, False),
            ("TOKEN", "false", False),
            ("__TOKEN", False, True),
        ],
        ids=["private", "public", "string_false", "private_prefix"],
    )
    def test_cli_parameter_override_retains_file_privacy(
        self, tmp_path, key, is_private, expected_private
    ):
        config_file = str(tmp_path / "config.yaml")
        self._write_param_config(
            config_file,
            {
                "HOST": "example.com",
                key: {"value": "old-secret", "is_private": is_private},
            },
        )

        result = read_config_from_file(
            config_file, param=[f"{key}=intermediate", f"{key}=new-secret"]
        )

        assert result.parameters[key].value == "new-secret"
        assert result.parameters[key].is_private is expected_private
        assert result.model_dump(mode="json")["parameters"][key] == (
            "***" if expected_private else "new-secret"
        )

    def test_invalid_elastic_verify_certs_with_file_parameters(self, tmp_path):
        """An unrecognised verify_certs value is rejected, not turned into False."""
        config_file = str(tmp_path / "config.yaml")
        self._write_param_config(config_file, {"HOST": "example.com"})
        with open(config_file) as f:
            config = yaml.safe_load(f)
        config["elastic"] = {"server": "https://$HOST", "verify_certs": "garbage"}
        with open(config_file, "w") as f:
            yaml.dump(config, f)

        with pytest.raises(ValidationError):
            read_config_from_file(config_file)

    def test_null_applications_with_file_parameters_is_a_validation_error(
        self, tmp_path
    ):
        """health_checks.applications: null fails validation, not with TypeError."""
        config_file = str(tmp_path / "config.yaml")
        self._write_param_config(
            config_file, {"HOST": "example.com"}, health_checks={"applications": None}
        )

        with pytest.raises(ValidationError):
            read_config_from_file(config_file)


class TestReadConfigValidation:
    def test_read_config_empty_file(self, tmp_path):
        """Empty YAML file should raise ValidationError from Pydantic (missing required fields)"""
        config_file = str(tmp_path / "empty.yaml")
        Path(config_file).touch()
        kubeconfig = _write_kubeconfig(tmp_path)
        with pytest.raises(ValidationError):
            read_config_from_file(config_file, kubeconfig=kubeconfig)

    def test_read_config_non_dict_root(self, tmp_path):
        """YAML with non-dict root (e.g. list) should raise ValueError"""
        config_file = str(tmp_path / "list.yaml")
        with open(config_file, "w") as f:
            f.write("- item1\n- item2")
        with pytest.raises(ValueError, match="must be a mapping"):
            read_config_from_file(config_file)

    def test_read_config_string_root(self, tmp_path):
        """YAML with string root should raise ValueError"""
        config_file = str(tmp_path / "string.yaml")
        with open(config_file, "w") as f:
            f.write("just a string")
        with pytest.raises(ValueError, match="must be a mapping"):
            read_config_from_file(config_file)


KUBECONFIG = "/tmp/kubeconfig"


class TestMergeComponents:
    def test_new_namespace_is_appended(self):
        existing = ClusterComponents(namespaces=[Namespace(name="a")])
        discovered = ClusterComponents(
            namespaces=[Namespace(name="a"), Namespace(name="b")]
        )
        merged = merge_components(existing, discovered)
        assert [n.name for n in merged.namespaces] == ["a", "b"]

    def test_new_pod_added_to_existing_namespace(self):
        existing = ClusterComponents(
            namespaces=[Namespace(name="a", pods=[Pod(name="p1")])]
        )
        discovered = ClusterComponents(
            namespaces=[Namespace(name="a", pods=[Pod(name="p1"), Pod(name="p2")])]
        )
        merged = merge_components(existing, discovered)
        assert [p.name for p in merged.namespaces[0].pods] == ["p1", "p2"]

    def test_duplicate_names_not_doubled(self):
        existing = ClusterComponents(
            namespaces=[Namespace(name="a", pods=[Pod(name="p1")])]
        )
        discovered = ClusterComponents(
            namespaces=[Namespace(name="a", pods=[Pod(name="p1")])]
        )
        merged = merge_components(existing, discovered)
        assert len(merged.namespaces) == 1
        assert len(merged.namespaces[0].pods) == 1

    def test_existing_disabled_flag_survives(self):
        existing = ClusterComponents(
            namespaces=[Namespace(name="a", pods=[Pod(name="p1", disabled=True)])]
        )
        discovered = ClusterComponents(
            namespaces=[Namespace(name="a", pods=[Pod(name="p1")])]
        )
        merged = merge_components(existing, discovered)
        assert merged.namespaces[0].pods[0].disabled is True

    def test_nodes_union_by_name(self):
        existing = ClusterComponents(nodes=[Node(name="n1")])
        discovered = ClusterComponents(nodes=[Node(name="n1"), Node(name="n2")])
        merged = merge_components(existing, discovered)
        assert [n.name for n in merged.nodes] == ["n1", "n2"]


def _write_existing(path, components):
    """Write a valid config file via the krkn-ai template."""
    data = components.model_dump(mode="json", warnings="none", exclude_defaults=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(create_krkn_ai_template(KUBECONFIG, data))


class TestSaveDiscovery:
    def test_skip_writes_when_file_absent(self, tmp_path):
        """Skip strategy creates file if it doesn't exist."""
        path = str(tmp_path / "krkn-ai.yaml")
        components = ClusterComponents(namespaces=[Namespace(name="shop")])
        save_discovery(path, "skip", components, KUBECONFIG)
        data = yaml.safe_load(open(path))
        names = [n["name"] for n in data["cluster_components"]["namespaces"]]
        assert "shop" in names

    def test_skip_leaves_existing_file_unchanged(self, tmp_path):
        """Skip strategy does nothing if file already exists."""
        path = str(tmp_path / "krkn-ai.yaml")
        with open(path, "w") as f:
            f.write("original: true\n")
        components = ClusterComponents(namespaces=[Namespace(name="shop")])
        save_discovery(path, "skip", components, KUBECONFIG)
        assert open(path).read() == "original: true\n"

    def test_overwrite_replaces_file(self, tmp_path):
        """Overwrite strategy replaces entire file with fresh discovery."""
        path = str(tmp_path / "krkn-ai.yaml")
        with open(path, "w") as f:
            f.write("original: true\n")
        components = ClusterComponents(namespaces=[Namespace(name="shop")])
        save_discovery(path, "overwrite", components, KUBECONFIG)
        data = yaml.safe_load(open(path))
        assert "original" not in data
        names = [n["name"] for n in data["cluster_components"]["namespaces"]]
        assert "shop" in names

    def test_merge_refreshes_status_but_keeps_disabled(self):
        """status is read from the cluster, so a component that has recovered is
        used again. disabled is the user's edit and stays."""
        existing = ClusterComponents(
            namespaces=[
                Namespace(
                    name="shop",
                    pods=[
                        Pod(
                            name="cart",
                            disabled=True,
                            status=False,
                            containers=[Container(name="main", status=False)],
                        ),
                        Pod(name="redis"),
                    ],
                )
            ],
            nodes=[Node(name="n1", status=False), Node(name="n2")],
        )
        discovered = ClusterComponents(
            namespaces=[
                Namespace(
                    name="shop",
                    pods=[
                        Pod(name="cart", containers=[Container(name="main")]),
                        Pod(name="redis", status=False),
                    ],
                )
            ],
            nodes=[Node(name="n1"), Node(name="n2", status=False)],
        )

        merged = merge_components(existing, discovered)

        cart, redis = merged.namespaces[0].pods
        assert (cart.disabled, cart.status, cart.containers[0].status) == (
            True,
            True,
            True,
        )
        assert redis.status is False
        assert [(n.name, n.status) for n in merged.nodes] == [
            ("n1", True),
            ("n2", False),
        ]

    def test_merge_gives_a_recovered_node_its_fresh_interfaces_and_resources(self):
        """A node saved while down has no interfaces and no free cpu or memory, so
        once it is up again it takes the values that were just discovered."""
        existing = ClusterComponents(
            nodes=[
                Node(name="n1", status=False, interfaces=[], free_cpu=-1, free_mem=-1),
                Node(name="n2", interfaces=["eth0"], free_cpu=2, free_mem=4),
            ]
        )
        discovered = ClusterComponents(
            nodes=[
                Node(
                    name="n1",
                    interfaces=["eth0", "eth1"],
                    free_cpu=3,
                    free_mem=8,
                ),
                Node(name="n2", status=False, interfaces=[], free_cpu=-1, free_mem=-1),
            ]
        )

        merged = merge_components(existing, discovered)

        n1, n2 = merged.nodes
        assert (n1.status, n1.interfaces, n1.free_cpu, n1.free_mem) == (
            True,
            ["eth0", "eth1"],
            3,
            8,
        )
        # A node that went down keeps the values it had when it was up
        assert (n2.status, n2.interfaces, n2.free_cpu, n2.free_mem) == (
            False,
            ["eth0"],
            2,
            4,
        )

    def test_merge_drops_items_that_were_down_and_are_gone(self):
        """A pod or node saved while down and since replaced is dropped, so its
        status: false no longer keeps the shared labels out. Items that were up
        or that the user disabled are kept."""
        existing = ClusterComponents(
            namespaces=[
                Namespace(
                    name="shop",
                    pods=[
                        Pod(
                            name="cart-old",
                            labels={"app": "cart"},
                            containers=[
                                Container(name="app", status=False),
                                Container(name="proxy"),
                            ],
                        ),
                        Pod(name="redis-old", status=False, disabled=True),
                        Pod(name="db-old"),
                        Pod(
                            name="web",
                            containers=[
                                Container(name="old-sidecar", status=False),
                                Container(name="main"),
                            ],
                        ),
                    ],
                )
            ],
            nodes=[Node(name="n1"), Node(name="n2", status=False)],
        )
        discovered = ClusterComponents(
            namespaces=[
                Namespace(
                    name="shop",
                    pods=[
                        Pod(
                            name="cart-new",
                            labels={"app": "cart"},
                            containers=[Container(name="app"), Container(name="proxy")],
                        ),
                        Pod(name="web", containers=[Container(name="main")]),
                    ],
                )
            ],
            nodes=[Node(name="n1"), Node(name="n3")],
        )

        merged = merge_components(existing, discovered)

        pods = {p.name: p for p in merged.namespaces[0].pods}
        assert sorted(pods) == ["cart-new", "db-old", "redis-old", "web"]
        assert [c.name for c in pods["web"].containers] == ["main"]
        assert [n.name for n in merged.nodes] == ["n1", "n3"]

    def test_merge_preserves_component_edits_and_adds_new(self, tmp_path):
        """Preserves per-component edits and adds new components on merge."""
        path = str(tmp_path / "krkn-ai.yaml")
        existing = ClusterComponents(
            namespaces=[Namespace(name="shop", pods=[Pod(name="redis", disabled=True)])]
        )
        _write_existing(path, existing)
        discovered = ClusterComponents(
            namespaces=[
                Namespace(name="shop", pods=[Pod(name="redis"), Pod(name="cart")]),
                Namespace(name="pay", pods=[Pod(name="ledger")]),
            ]
        )
        save_discovery(path, "merge", discovered, KUBECONFIG)
        data = yaml.safe_load(open(path))
        shop = next(
            n for n in data["cluster_components"]["namespaces"] if n["name"] == "shop"
        )
        redis = next(p for p in shop["pods"] if p["name"] == "redis")
        assert redis["disabled"] is True
        names = [n["name"] for n in data["cluster_components"]["namespaces"]]
        assert "pay" in names

    def test_merge_preserves_non_component_edits(self, tmp_path):
        """Merge keeps non-component edits."""
        path = str(tmp_path / "krkn-ai.yaml")
        existing = ClusterComponents(namespaces=[Namespace(name="shop")])
        _write_existing(path, existing)
        # edit a few non-component fields
        doc = yaml.safe_load(open(path))
        doc["generations"] = 50
        doc["population_size"] = 30
        doc["fitness_function"]["query"] = "sum(my_custom_metric)"
        doc["scenario"]["pvc-scenarios"]["enable"] = True
        with open(path, "w") as f:
            yaml.safe_dump(doc, f)

        discovered = ClusterComponents(namespaces=[Namespace(name="pay")])
        save_discovery(path, "merge", discovered, KUBECONFIG)

        result = yaml.safe_load(open(path))
        # edits survived
        assert result["generations"] == 50
        assert result["population_size"] == 30
        assert result["fitness_function"]["query"] == "sum(my_custom_metric)"
        assert result["scenario"]["pvc-scenarios"]["enable"] is True
        # new component added
        names = [n["name"] for n in result["cluster_components"]["namespaces"]]
        assert "pay" in names and "shop" in names

    def test_merge_keeps_secrets_and_parameters(self, tmp_path):
        """Merge keeps elastic.password and parameters."""
        path = str(tmp_path / "krkn-ai.yaml")
        _write_existing(path, ClusterComponents(namespaces=[Namespace(name="shop")]))
        doc = yaml.safe_load(open(path))
        doc["elastic"] = {"enable": True, "server": "https://es", "password": "s3cret"}
        doc["parameters"] = {"TOKEN": {"value": "abc", "is_private": False}}
        with open(path, "w") as f:
            yaml.safe_dump(doc, f)

        discovered = ClusterComponents(namespaces=[Namespace(name="pay")])
        save_discovery(path, "merge", discovered, KUBECONFIG)

        result = yaml.safe_load(open(path))
        assert result["elastic"]["password"] == "s3cret"  # not dropped
        assert result["parameters"]["TOKEN"]["value"] == "abc"  # not collapsed
        names = [n["name"] for n in result["cluster_components"]["namespaces"]]
        assert "pay" in names and "shop" in names

    def test_merge_keeps_parameter_placeholders(self, tmp_path):
        """Merge works on a config whose values use $PARAM placeholders that
        are only filled in with -p at run time, and keeps them as written."""
        path = str(tmp_path / "krkn-ai.yaml")
        _write_existing(path, ClusterComponents(namespaces=[Namespace(name="shop")]))
        doc = yaml.safe_load(open(path))
        doc["health_checks"] = {
            "applications": [{"name": "cart", "url": "$HOST/cart/add/1/Watson/1"}]
        }
        with open(path, "w") as f:
            yaml.safe_dump(doc, f)

        discovered = ClusterComponents(namespaces=[Namespace(name="pay")])
        save_discovery(path, "merge", discovered, KUBECONFIG)

        result = yaml.safe_load(open(path))
        names = [n["name"] for n in result["cluster_components"]["namespaces"]]
        assert "pay" in names and "shop" in names
        url = result["health_checks"]["applications"][0]["url"]
        assert url == "$HOST/cart/add/1/Watson/1"

    @pytest.mark.parametrize(
        "section, value",
        [
            ("cluster_components", {"namespaces": "shop"}),
            ("cluster_components", None),
            ("fitness_function", None),
            ("fitness_function", {"items": ["up"]}),
        ],
    )
    def test_merge_leaves_file_unchanged_when_merged_section_invalid(
        self, tmp_path, section, value
    ):
        """Merge writes into cluster_components and fitness_function; if either
        is invalid the file is left unchanged with a warning, not a crash."""
        path = str(tmp_path / "krkn-ai.yaml")
        _write_existing(path, ClusterComponents(namespaces=[Namespace(name="shop")]))
        doc = yaml.safe_load(open(path))
        doc[section] = value
        with open(path, "w") as f:
            yaml.safe_dump(doc, f)
        original = open(path).read()

        discovered = ClusterComponents(namespaces=[Namespace(name="pay")])
        queries = [{"query": "up", "type": "point", "weight": 1, "enabled": True}]
        with patch("krkn_ai.utils.fs.logger") as mock_logger:
            save_discovery(
                path, "merge", discovered, KUBECONFIG, fitness_queries=queries
            )
            assert mock_logger.warning.called
        assert open(path).read() == original

    def test_merge_safe_to_repeat(self, tmp_path):
        """Running merge twice produces the same result."""
        path = str(tmp_path / "krkn-ai.yaml")
        existing = ClusterComponents(
            namespaces=[Namespace(name="shop", pods=[Pod(name="redis")])]
        )
        _write_existing(path, existing)
        discovered = ClusterComponents(
            namespaces=[Namespace(name="shop", pods=[Pod(name="redis")])]
        )
        save_discovery(path, "merge", discovered, KUBECONFIG)
        first = open(path).read()
        save_discovery(path, "merge", discovered, KUBECONFIG)
        assert open(path).read() == first

    def test_merge_leaves_invalid_file_unchanged(self, tmp_path):
        """Invalid existing file is left unchanged on merge."""
        path = str(tmp_path / "krkn-ai.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write("not: [a, valid, krkn-ai, config\n")  # malformed YAML
        original = open(path).read()
        discovered = ClusterComponents(namespaces=[Namespace(name="shop")])

        with patch("krkn_ai.utils.fs.logger") as mock_logger:
            save_discovery(path, "merge", discovered, KUBECONFIG)
            assert mock_logger.warning.called
        assert open(path).read() == original

    def test_skip_and_overwrite_emit_warnings(self, tmp_path):
        """Skip and overwrite both warn the user about the existing file."""
        path = str(tmp_path / "krkn-ai.yaml")
        with open(path, "w") as f:
            f.write("original: true\n")
        components = ClusterComponents(namespaces=[Namespace(name="shop")])

        with patch("krkn_ai.utils.fs.logger") as mock_logger:
            save_discovery(path, "skip", components, KUBECONFIG)
            assert mock_logger.warning.called

        with patch("krkn_ai.utils.fs.logger") as mock_logger:
            save_discovery(path, "overwrite", components, KUBECONFIG)
            assert mock_logger.warning.called

    def test_merge_writes_fresh_when_file_absent(self, tmp_path):
        """Merge on a missing file falls back to a fresh write."""
        path = str(tmp_path / "krkn-ai.yaml")
        components = ClusterComponents(namespaces=[Namespace(name="shop")])
        save_discovery(path, "merge", components, KUBECONFIG)
        data = yaml.safe_load(open(path))
        names = [n["name"] for n in data["cluster_components"]["namespaces"]]
        assert "shop" in names

    def test_overwrite_applies_scenario_enables(self, tmp_path):
        """Overwrite applies scenario enables."""
        path = str(tmp_path / "krkn-ai.yaml")
        with open(path, "w") as f:
            f.write("original: true\n")
        components = ClusterComponents(namespaces=[Namespace(name="shop")])
        from krkn_ai.models.scenario.factory import scenario_specs

        enables = {n: n == "pvc_scenarios" for n, _ in scenario_specs}
        save_discovery(
            path,
            "overwrite",
            components,
            KUBECONFIG,
            scenario_enables=enables,
        )
        data = yaml.safe_load(open(path))
        assert data["scenario"]["pvc-scenarios"]["enable"] is True
        assert data["scenario"]["pod-scenarios"]["enable"] is False

    def test_overwrite_without_enables_disables_all(self, tmp_path):
        """No scenario_enables disables all scenarios."""
        path = str(tmp_path / "krkn-ai.yaml")
        components = ClusterComponents(namespaces=[Namespace(name="shop")])
        save_discovery(path, "overwrite", components, KUBECONFIG)
        data = yaml.safe_load(open(path))
        assert data["scenario"]["pod-scenarios"]["enable"] is False
        assert data["scenario"]["pvc-scenarios"]["enable"] is False

    def test_merge_existing_ignores_scenario_enables(self, tmp_path):
        """Merge keeps the user's scenario flags."""
        path = str(tmp_path / "krkn-ai.yaml")
        _write_existing(path, ClusterComponents(namespaces=[Namespace(name="shop")]))
        discovered = ClusterComponents(namespaces=[Namespace(name="pay")])
        from krkn_ai.models.scenario.factory import scenario_specs

        enables = {n: n == "pvc_scenarios" for n, _ in scenario_specs}
        save_discovery(
            path,
            "merge",
            discovered,
            KUBECONFIG,
            scenario_enables=enables,
        )
        data = yaml.safe_load(open(path))
        assert data["scenario"]["pvc-scenarios"]["enable"] is False
        assert data["scenario"]["pod-scenarios"]["enable"] is False

    def test_strategy_is_case_insensitive(self, tmp_path):
        """Strategy matching ignores case (e.g. SKIP behaves like skip)."""
        path = str(tmp_path / "krkn-ai.yaml")
        with open(path, "w") as f:
            f.write("original: true\n")
        components = ClusterComponents(namespaces=[Namespace(name="shop")])
        save_discovery(path, "SKIP", components, KUBECONFIG)
        assert open(path).read() == "original: true\n"

    def test_merge_leaves_invalid_config_unchanged(self, tmp_path):
        """Valid YAML with wrong schema is left unchanged on merge."""
        path = str(tmp_path / "krkn-ai.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write("some_field: value\n")  # valid YAML, not a valid krkn-ai config
        original = open(path).read()
        discovered = ClusterComponents(namespaces=[Namespace(name="shop")])

        with patch("krkn_ai.utils.fs.logger") as mock_logger:
            save_discovery(path, "merge", discovered, KUBECONFIG)
            assert mock_logger.warning.called
        assert open(path).read() == original

    def test_overwrite_writes_when_file_absent(self, tmp_path):
        """Overwrite strategy creates a fresh file when none exists."""
        path = str(tmp_path / "krkn-ai.yaml")
        components = ClusterComponents(namespaces=[Namespace(name="shop")])
        save_discovery(path, "overwrite", components, KUBECONFIG)
        data = yaml.safe_load(open(path))
        names = [n["name"] for n in data["cluster_components"]["namespaces"]]
        assert "shop" in names
