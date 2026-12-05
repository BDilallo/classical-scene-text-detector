import copy
import yaml
# Load the YAML config and apply the ablation overrides.


# Read a YAML config file into a dict.
def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# Copy of cfg with 'section.key=value' overrides applied; values are parsed as YAML.
def apply_overrides(cfg, overrides):
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        dotted, _, raw = item.partition("=")
        *path, key = dotted.split(".")
        node = cfg
        for part in path:
            node = node[part]
        if key not in node:
            raise KeyError(f"unknown config key {dotted!r}")
        node[key] = yaml.safe_load(raw)
    return cfg
