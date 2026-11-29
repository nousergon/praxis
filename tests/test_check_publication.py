import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_publication", Path(__file__).resolve().parent.parent / "scripts" / "check_publication.py")
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_clean_text_has_no_findings():
    assert mod.findings("queue order is computed from recorded facts") == []


def test_each_pattern_is_caught():
    assert mod.findings("arn:aws:iam::" + "1" * 12 + ":role/x") == ["cloud resource name"]
    assert mod.findings("account " + "2" * 12) == ["cloud account id"]
    assert mod.findings("AKIA" + "A" * 16) == ["access key id"]
    assert mod.findings("-----BEGIN RSA PRIVATE KEY-----") == ["private key block"]
    assert mod.findings("i-" + "0" * 17) == ["instance id"]


def test_package_imports():
    import praxis

    assert praxis.__version__
