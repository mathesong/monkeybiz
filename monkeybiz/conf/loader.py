"""Load, validate and expose the settings and the species definition of a run.

Two parts make a :class:`MonkeybizConfig`:

* **settings** (``cfg.settings``): every processing setting that is not a property of
  the animal (head motion correction, PET reference, CT handling, coregistration, QC
  thresholds), validated against ``schema/settings.schema.json``. Every key has a schema
  ``default``, the built-in value; an optional ``--config FILE.json`` sets any of them,
  grouped exactly as the schema (``{"hmc": {"fwhm_mm": 3.5}}``), and command-line flags
  are applied last (:meth:`MonkeybizConfig.with_overrides`). Precedence: flag, then file,
  then default. The effective settings are one canonical JSON text
  (:func:`settings_json`) whose sha256 is the settings checksum recorded in every
  sidecar.
* **species** (``cfg.species``): the bundled definition (``species/<name>.yaml``,
  ``schema/species.schema.json``) or a custom file (``--species-file``). Under
  ``--species auto`` (the default) the run-level configuration has no species
  (``cfg.species is None``); each participant's species is read from ``participants.tsv``
  (:func:`species_for`, the table ``species/autodetect.json``) and the subject's
  configuration is ``cfg.with_species(name)``.

The config file may also hold a top-level ``species`` group (:data:`SPECIES_GROUP`),
for example ``{"species": {"reference_regions": {"semiovale": {"erode_mm": 1.0}}}}``. It
is not a setting: :meth:`MonkeybizConfig.with_species` deep-merges it onto the selected
(or autodetected) species definition (:func:`merge_species`: mappings merge, anything
else, lists included, replaces) before validation against the species schema, so an
unknown key is an error with its path in the config file. The merged definition is the
one checksummed and recorded: its species :class:`ConfigFile` is the canonical JSON of
the merged definition (``logs/species-<name>-<sha12>.json``, written with the settings
file), so a species group changes the species checksum.

Before validation the loader fills in every schema ``default`` the data leaves out
(:func:`fill_defaults`, recursively through nested objects), so a config file holds only
what differs from the defaults and the loaded configuration shows the resolved values.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

CONF_DIR = Path(__file__).resolve().parent
SCHEMA_DIR = CONF_DIR / "schema"
SPECIES_DIR = CONF_DIR / "species"
DATA_DIR = CONF_DIR.parent / "data"
#: The two validated parts of a configuration (one schema each).
PARTS = ("species", "settings")
#: The species autodetection table (``--species auto``).
AUTODETECT_FILE = SPECIES_DIR / "autodetect.json"
#: ``--species`` value that reads each participant's species from ``participants.tsv``.
AUTO = "auto"
#: Top-level key of the config file that overrides the species definition (not a setting).
SPECIES_GROUP = "species"


class ConfigError(ValueError):
    """Raised when the settings or a species definition cannot be found, parsed or validated."""


class ConfigNamespace(Mapping):
    """Read-only, attribute-accessible view of a nested configuration mapping.

    Nested mappings become ``ConfigNamespace`` instances and lists become tuples, so
    ``cfg.species.template.registration_res_mm`` and
    ``cfg.species["template"]["registration_res_mm"]`` are equivalent.
    """

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]):
        """Wrap ``data``, freezing nested mappings and lists."""
        object.__setattr__(self, "_data", {k: _freeze(v) for k, v in data.items()})

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_data":
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ConfigNamespace is read-only; use with_overrides()")

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __reduce__(self) -> tuple[type, tuple[dict[str, Any]]]:
        return (ConfigNamespace, (self.to_dict(),))

    def __repr__(self) -> str:
        return f"ConfigNamespace({self.to_dict()!r})"

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, mutable ``dict`` copy (lists instead of tuples)."""
        return {k: _thaw(v) for k, v in self._data.items()}


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return ConfigNamespace(value)
    if isinstance(value, list | tuple):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, ConfigNamespace):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class ConfigFile:
    """Provenance of one configuration file.

    Attributes:
        layer: ``"species"`` (the species definition), ``"config"`` (the ``--config``
            file) or ``"settings"`` (the effective settings JSON of the run).
        path: Absolute path of the file (for ``settings``, where the run writes it).
        sha256: sha256 of the file bytes.
        name: The species definition's ``name`` (``species`` only).
    """

    layer: str
    path: str
    sha256: str
    name: str | None = None

    def to_dict(self) -> dict[str, str]:
        """Return ``{layer, [name,] path, sha256}``."""
        out = {"layer": self.layer}
        if self.name is not None:
            out["name"] = self.name
        return {**out, "path": self.path, "sha256": self.sha256}


def settings_json(settings: Mapping[str, Any]) -> str:
    """The canonical JSON text of a settings mapping (sorted keys, 2-space indent).

    Its sha256 is the settings checksum; the run writes exactly this text.
    """
    data = settings.to_dict() if isinstance(settings, ConfigNamespace) else dict(settings)
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def settings_file_name(sha256: str) -> str:
    """``settings-<first 12 hex digits>.json``: the run's effective settings file name."""
    return f"settings-{sha256[:12]}.json"


def species_file_name(name: str, sha256: str) -> str:
    """``species-<name>-<first 12 hex digits>.json``: a merged species definition's file."""
    return f"species-{name}-{sha256[:12]}.json"


def merge_species(data: dict, patch: Mapping[str, Any]) -> list[tuple[str, ...]]:
    """Deep-merge the config file's ``species`` group onto a species definition, in place.

    A mapping merges into a mapping key by key; anything else (a list, a number, a
    mapping over a non-mapping) replaces the value. A key the definition lacks is added
    (a new reference region, or an optional key such as ``cerebrum``); the schema
    validation that follows rejects one the schema does not allow.

    Returns:
        The key paths the patch set or added (for the error messages).
    """
    touched: list[tuple[str, ...]] = []

    def merge(node: dict, values: Mapping[str, Any], path: tuple[str, ...]) -> None:
        for key, value in values.items():
            here = (*path, key)
            touched.append(here)
            if isinstance(value, Mapping) and isinstance(node.get(key), dict):
                merge(node[key], value, here)
            else:
                node[key] = copy.deepcopy(value)

    merge(data, patch, ())
    return touched


def _json_path(keys) -> str:
    return "$" + "".join(f"[{k}]" if isinstance(k, int) else f".{k}" for k in keys)


def _patched_species_errors(
    data: dict, touched: list[tuple[str, ...]], species_path: str, config_path: str
) -> list[str]:
    """Schema and cross-field errors of a species definition merged with a species group.

    An error at a key the group set is reported against the config file, with the key's
    path there (``$.species.<key>...``); an unknown key the group added reads "unknown
    key"; any other error names the species file and the group.
    """
    set_by_patch = set(touched)
    source = f"{species_path} + {config_path} ({SPECIES_GROUP} group)"
    lines = []
    for e in sorted(_validator("species").iter_errors(data), key=lambda e: list(e.absolute_path)):
        path = tuple(e.absolute_path)
        if e.validator == "additionalProperties" and isinstance(e.instance, dict):
            allowed = set(e.schema.get("properties", {}))
            extra = [k for k in e.instance if k not in allowed]
            ours = [k for k in extra if (*path, k) in set_by_patch]
            lines += [f"{config_path}: {_json_path((SPECIES_GROUP, *path, k))}: unknown key "
                      "(not in the species definition schema)" for k in ours]  # fmt: skip
            if len(ours) == len(extra):
                continue
        if any(path[: len(t)] == t for t in set_by_patch):
            lines.append(f"{config_path}: {_json_path((SPECIES_GROUP, *path))}: {e.message}")
        else:
            lines.append(f"{source}: {e.json_path}: {e.message}")
    lines += [f"{source}: {msg}" for msg in _cross_field_errors("species", data)]
    return lines


@dataclass(frozen=True)
class MonkeybizConfig:
    """The validated settings and species definition of a run, with their provenance.

    Attributes:
        settings: The effective settings (schema defaults, config file, then overrides).
        species: The species definition, or None under ``--species auto`` before a
            subject's species is known (:meth:`with_species`).
        species_file: Provenance of the species definition (None with no species).
        config_file: Provenance of the ``--config`` file (None without one).
        settings_path: Where the run writes the effective settings
            (``<output>/logs/settings-<sha>.json``, :meth:`with_settings_path`); empty
            until then.
        overrides: Dotted-key overrides applied on top of the files (``settings.*`` and
            ``species.*``; a ``species.*`` override waits for :meth:`with_species` when
            there is no species yet).
        species_patch: The config file's ``species`` group (:data:`SPECIES_GROUP`),
            merged onto every species definition by :meth:`with_species`; empty without.
        species_text: The canonical JSON of the species definition merged with
            ``species_patch`` (its sha256 is the species checksum); empty without a group.
    """

    settings: ConfigNamespace
    species: ConfigNamespace | None = None
    species_file: ConfigFile | None = None
    config_file: ConfigFile | None = None
    settings_path: str = ""
    overrides: ConfigNamespace = field(default_factory=lambda: ConfigNamespace({}))
    species_patch: ConfigNamespace = field(default_factory=lambda: ConfigNamespace({}))
    species_text: str = field(default="", repr=False)

    @property
    def settings_sha256(self) -> str:
        """sha256 of :func:`settings_json` of the effective settings."""
        return hashlib.sha256(settings_json(self.settings).encode()).hexdigest()

    @property
    def settings_record(self) -> ConfigFile:
        """The ``settings`` :class:`ConfigFile` (path empty until :meth:`with_settings_path`)."""
        return ConfigFile("settings", self.settings_path, self.settings_sha256)

    @property
    def config_files(self) -> tuple[ConfigFile, ...]:
        """Species definition (when known), config file (when given), then settings."""
        return tuple(
            f for f in (self.species_file, self.config_file, self.settings_record) if f
        )

    @property
    def species_name(self) -> str | None:
        """The species definition's ``name`` (``cynomolgus``), or None."""
        return self.species.name if self.species is not None else None

    def _need_species(self) -> ConfigNamespace:
        if self.species is None:
            raise ConfigError("no species chosen yet (--species auto): use with_species()")
        return self.species

    @property
    def default_atlases(self) -> list[str]:
        """Labels of the atlases processed when ``--seg`` is not given."""
        return [a.label for a in self._need_species().atlases if a.default]

    @property
    def default_reference_regions(self) -> list[str]:
        """Names of the reference regions processed when ``--ref-mask-name`` is not given."""
        return [n for n, r in self._need_species().reference_regions.items() if r.default]

    def to_dict(self) -> dict[str, Any]:
        """Return the whole configuration as plain Python objects (JSON-serialisable)."""
        return {
            "species": self.species.to_dict() if self.species is not None else None,
            "settings": self.settings.to_dict(),
            "config_files": [f.to_dict() for f in self.config_files],
            "overrides": self.overrides.to_dict(),
        }

    def with_settings_path(self, path: str | Path) -> MonkeybizConfig:
        """Return a copy recording where the effective settings JSON is written."""
        return replace(self, settings_path=str(Path(path).absolute()))

    def write_settings(self, directory: str | Path) -> tuple[MonkeybizConfig, Path]:
        """Write the effective settings JSON into ``directory`` (its checksum file name).

        A species definition merged with the config file's ``species`` group is written
        next to it (:meth:`with_species`).

        Returns:
            ``(cfg, path)``: a copy of this configuration recording the path, and the path.
        """
        path = Path(directory) / settings_file_name(self.settings_sha256)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = settings_json(self.settings)
        if not path.is_file() or path.read_text() != text:
            path.write_text(text)
        cfg = self.with_settings_path(path)
        if cfg.species_file is not None and cfg.species_text and not cfg.species_file.path:
            cfg = replace(cfg, species_file=cfg._write_species(cfg.species_file))
        return cfg, path

    def _write_species(self, record: ConfigFile) -> ConfigFile:
        """Write the merged species definition next to the settings file, when that is known.

        Returns:
            ``record`` with the written path (unchanged before :meth:`write_settings`).
        """
        if not self.settings_path:
            return record
        out = Path(self.settings_path).parent / species_file_name(str(record.name),
                                                                   record.sha256)  # fmt: skip
        if not out.is_file() or out.read_text() != self.species_text:
            out.write_text(self.species_text)
        return replace(record, path=str(out))

    def with_species(self, species: str | Path) -> MonkeybizConfig:
        """Return a copy with the species definition ``species`` (bundled name or path).

        The config file's ``species`` group (``species_patch``, :func:`merge_species`) is
        merged onto it and the merged definition validated; its record then has the
        sha256 of the merged definition's canonical JSON and, once the settings path is
        known, the path of that JSON (``logs/species-<name>-<sha12>.json``). The
        ``species.*`` command-line overrides are applied after (they are recorded as
        overrides, not in the checksum).

        Raises:
            ConfigError: The definition is not found, or it (with the overrides) is invalid.
        """
        data, record = load_species_data(species)
        data = copy.deepcopy(data)
        source = record.path
        text = ""
        if len(self.species_patch):
            touched = merge_species(data, self.species_patch.to_dict())
            config_path = self.config_file.path if self.config_file else "config file"
            errors = _patched_species_errors(data, touched, source, config_path)
            if errors:
                raise ConfigError("invalid configuration:\n" + "\n".join(errors))
            text = settings_json(data)
            record = replace(record, path="", sha256=_sha256(text.encode()))
            source = f"{source} + {config_path} ({SPECIES_GROUP} group)"
        species_overrides = {
            k: v for k, v in self.overrides.to_dict().items() if k.startswith("species.")
        }
        _apply(data, {k.split(".", 1)[1]: v for k, v in species_overrides.items()}, "species")
        errors = _validation_errors("species", data, f"{source} + overrides")
        if errors:
            raise ConfigError("invalid configuration:\n" + "\n".join(errors))
        cfg = replace(self, species=ConfigNamespace(data), species_file=record,
                      species_text=text)  # fmt: skip
        if text:
            cfg = replace(cfg, species_file=cfg._write_species(record))
        return cfg

    def with_overrides(self, **overrides: Any) -> MonkeybizConfig:
        """Return a new config with dotted-key values replaced and revalidated.

        Args:
            **overrides: Keys of the form ``"settings.<key>[.<key>...]"`` or
                ``"species.<key>[...]"``, for example
                ``with_overrides(**{"settings.hmc.fwhm_mm": 4.0})``. A ``species`` key
                without a species yet is kept and applied by :meth:`with_species`.

        Returns:
            A new :class:`MonkeybizConfig`; this instance is unchanged.

        Raises:
            ConfigError: If a key does not name an existing mapping path or the
                result fails schema validation.
        """
        parts: dict[str, dict | None] = {
            "settings": self.settings.to_dict(),
            "species": self.species.to_dict() if self.species is not None else None,
        }
        for dotted in overrides:
            part = dotted.split(".", 1)[0]
            if part not in PARTS or "." not in dotted:
                raise ConfigError(
                    f"override {dotted!r}: key must start with one of {', '.join(PARTS)}"
                    " followed by at least one field"
                )
        for part in PARTS:
            given = {k.split(".", 1)[1]: v for k, v in overrides.items()
                     if k.startswith(part + ".")}  # fmt: skip
            if given and parts[part] is not None:
                _apply(parts[part], given, part)
        sources = {"settings": self.config_file.path if self.config_file else "defaults",
                   "species": (self.species_file.path or "species definition merged with "
                               f"the config file's {SPECIES_GROUP} group")
                   if self.species_file else "species"}  # fmt: skip
        errors = []
        for part in PARTS:
            if parts[part] is not None:
                errors += _validation_errors(part, parts[part], f"{sources[part]} + overrides")
        if errors:
            raise ConfigError("invalid configuration:\n" + "\n".join(errors))
        return replace(
            self,
            settings=ConfigNamespace(parts["settings"]),
            species=ConfigNamespace(parts["species"]) if parts["species"] is not None else None,
            overrides=ConfigNamespace({**self.overrides.to_dict(), **overrides}),
        )


def _apply(data: dict, overrides: Mapping[str, Any], part: str) -> None:
    """Set dotted keys of ``data`` in place (every parent must be an existing mapping)."""
    for dotted, value in overrides.items():
        keys = dotted.split(".")
        node = data
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                raise ConfigError(f"override {part}.{dotted!r}: {key!r} is not a mapping")
            node = node[key]
        node[keys[-1]] = copy.deepcopy(value)


def available(layer: str = "species") -> list[str]:
    """Return the names of the bundled species definitions (``layer`` must be ``species``)."""
    if layer != "species":
        raise ValueError(f"only species definitions are bundled, not {layer!r}")
    return sorted(p.stem for p in SPECIES_DIR.glob("*.yaml"))


def resolve_species_path(value: str | Path) -> Path:
    """Resolve a bundled species name (``"cynomolgus"``) or the path of a YAML file."""
    as_path = Path(value)
    is_name = (
        not isinstance(value, Path)
        and len(as_path.parts) == 1
        and as_path.suffix not in (".yaml", ".yml")
    )
    path = SPECIES_DIR / f"{value}.yaml" if is_name else as_path
    if not path.is_file():
        hint = f"; bundled species: {', '.join(available())}" if is_name else ""
        raise ConfigError(f"species definition not found: {path}{hint}")
    return path.resolve()


@cache
def species_table() -> dict[str, str]:
    """The autodetection table: lower-case BIDS species name -> bundled definition name."""
    names = json.loads(AUTODETECT_FILE.read_text())["names"]
    return {" ".join(k.split()).lower(): v for k, v in names.items()}


def accepted_species_names() -> list[str]:
    """The species names of the autodetection table as written there (for messages)."""
    return list(json.loads(AUTODETECT_FILE.read_text())["names"])


def species_for(value: str | None) -> str | None:
    """The bundled definition for a ``participants.tsv`` species value, or None.

    Case and spacing are ignored. A binomial key matches exactly; a one-word key (a
    genus) matches every species of that genus.
    """
    if value is None:
        return None
    norm = " ".join(str(value).split()).lower()
    if not norm:
        return None
    table = species_table()
    if norm in table:
        return table[norm]
    return table.get(norm.split(" ", 1)[0])  # a one-word key: the genus


def resolve_lut(lut: str | Path) -> Path:
    """Resolve an atlas ``lut`` value: relative to the package data directory.

    Args:
        lut: The ``atlases[].lut`` value from the species definition, for example
            ``"luts/CHARM2.tsv"``. An absolute path is returned unchanged.

    Returns:
        The absolute path of the look-up table (not checked for existence).
    """
    return (DATA_DIR / lut).resolve()


@cache
def _validator(part: str) -> Draft202012Validator:
    schema = json.loads((SCHEMA_DIR / f"{part}.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def schema(part: str = "settings") -> dict[str, Any]:
    """The JSON schema of ``settings`` or ``species`` (a copy)."""
    return copy.deepcopy(_validator(part).schema)


def fill_defaults(schema: Mapping[str, Any], data: Any) -> Any:
    """Fill in the JSON-schema ``default`` values missing from ``data`` (in place).

    For every ``properties`` entry of ``schema`` absent from the mapping ``data`` and
    carrying a ``default``, the default (a copy) is inserted; nested mappings are filled
    from their own property schemas. Anything that is not a mapping is returned
    unchanged (validation reports it).

    Args:
        schema: A JSON schema (or subschema) with ``properties``.
        data: The parsed YAML layer (or a nested mapping of it).

    Returns:
        ``data``.
    """
    if not isinstance(data, dict):
        return data
    for key, sub in schema.get("properties", {}).items():
        if not isinstance(sub, Mapping):
            continue
        if key not in data and "default" in sub:
            data[key] = copy.deepcopy(sub["default"])
        if isinstance(data.get(key), dict):
            fill_defaults(sub, data[key])
    return data


def _validation_errors(part: str, data: Any, source: str) -> list[str]:
    """Return every schema and cross-field error of one part, as readable lines."""
    errors = sorted(_validator(part).iter_errors(data), key=lambda e: list(e.absolute_path))
    lines = [f"{source}: {e.json_path}: {e.message}" for e in errors]
    lines += [f"{source}: {msg}" for msg in _cross_field_errors(part, data)]
    return lines


def _cross_field_errors(part: str, data: Any) -> list[str]:
    """Checks JSON schema cannot express: unique labels, references, level lengths, window
    order, the head-drift warning threshold not below the advisory one, the cavity
    regrowth not below the opening.

    Runs alongside schema validation, so every check first confirms that the keys it
    inspects exist with the expected type and silently skips otherwise (the schema
    error already reports that).
    """
    if not isinstance(data, dict):
        return []
    out: list[str] = []
    if part == "species":
        atlases = data.get("atlases")
        atlases = [a for a in atlases if isinstance(a, dict)] if isinstance(atlases, list) else []
        labels = [a["label"] for a in atlases if isinstance(a.get("label"), str)]
        dupes = sorted({x for x in labels if labels.count(x) > 1})
        if dupes:
            out.append(f"$.atlases: duplicate atlas labels {dupes}")
        for i, atlas in enumerate(atlases):
            lut = atlas.get("lut")
            if isinstance(lut, str) and lut and not resolve_lut(lut).is_file():
                out.append(f"$.atlases[{i}].lut: {lut!r} not found at {resolve_lut(lut)}")
        regions = data.get("reference_regions")
        for name, ref in (regions.items() if isinstance(regions, dict) else []):
            if not isinstance(ref, dict):
                continue
            where = f"$.reference_regions.{name}"
            holders = [(where, ref)]
            if ref.get("type") == "recipe" and isinstance(ref.get("cerebrum"), dict):
                holders = [(f"{where}.cerebrum", ref["cerebrum"])]
            if ref.get("type") == "recipe" and ref.get("recipe") == "lowspill_wm":
                structures = ref.get("structures")
                holders = [(f"{where}.structures[{i}]", s)
                           for i, s in enumerate(structures if isinstance(structures, list)
                                                 else [])
                           if isinstance(s, dict)]  # fmt: skip
                if isinstance(ref.get("infratentorial"), dict):
                    holders.append((f"{where}.infratentorial", ref["infratentorial"]))
            for here, holder in holders:
                atlas = holder.get("atlas")
                if isinstance(atlas, str) and atlas not in labels:
                    out.append(f"{here}.atlas: {atlas!r} is not an atlas label (known: "
                               f"{', '.join(labels)})")  # fmt: skip
    bmr = data.get("brain_mask_refinement") if part == "species" else None
    if isinstance(bmr, dict):
        opening, regrowth = bmr.get("cavity_opening_mm"), bmr.get("cavity_regrowth_mm")
        if (isinstance(opening, int | float) and isinstance(regrowth, int | float)
                and opening > 0 and regrowth < opening):  # fmt: skip
            out.append(f"$.brain_mask_refinement.cavity_regrowth_mm: {regrowth} is below "
                       f"cavity_opening_mm {opening} (the regrowth must at least restore "
                       "what the opening's erosion removed)")  # fmt: skip
    if part == "settings" and isinstance(data.get("petref"), dict):
        window = data["petref"].get("window_min")
        if (
            isinstance(window, list)
            and len(window) == 2
            and all(isinstance(v, int | float) for v in window)
            and not window[0] < window[1]
        ):
            out.append(f"$.petref.window_min: start {window[0]} is not before end {window[1]}")
    if part == "settings" and isinstance(data.get("coreg"), dict):
        rng = data["coreg"].get("affine_scale_range")
        if (
            isinstance(rng, list)
            and len(rng) == 2
            and all(isinstance(v, int | float) for v in rng)
            and not rng[0] < rng[1]
        ):
            out.append(f"$.coreg.affine_scale_range: min {rng[0]} is not below max {rng[1]}")
    mc = data.get("motion_check") if part == "settings" else None
    if isinstance(mc, dict):
        lim, warn = mc.get("max_displacement_mm"), mc.get("warn_displacement_mm")
        if isinstance(lim, int | float) and isinstance(warn, int | float) and warn < lim:
            out.append(f"$.motion_check.warn_displacement_mm: {warn} is below "
                       f"max_displacement_mm {lim} (the warning threshold must be at least "
                       "the advisory threshold)")  # fmt: skip
    levels = {"species": "normalisation", "settings": "coreg"}.get(part)
    block = data.get(levels) if levels else None
    if isinstance(block, dict):
        shrink, sigmas = block.get("shrink_factors"), block.get("smoothing_sigmas")
        if isinstance(shrink, list) and isinstance(sigmas, list) and len(shrink) != len(sigmas):
            out.append(f"$.{levels}: shrink_factors and smoothing_sigmas differ in length")
        if part == "species" and isinstance(shrink, list):
            out += _iteration_length_errors(block, len(shrink))
    return out


def _iteration_length_errors(norm: dict[str, Any], n_levels: int) -> list[str]:
    """Per-level iteration lists of the species normalisation block must fit the pyramid."""
    out = []
    reg = norm.get("registration")
    if isinstance(reg, dict):
        for key in ("rigid_iterations", "affine_iterations", "syn_iterations"):
            its = reg.get(key)
            if isinstance(its, list) and len(its) != n_levels:
                out.append(
                    f"$.normalisation.registration.{key}: {len(its)} levels, but "
                    f"shrink_factors has {n_levels}"
                )
    bex = norm.get("brain_extraction")
    if isinstance(bex, dict):
        aff, syn = bex.get("affine_iterations"), bex.get("syn_iterations")
        if isinstance(aff, list) and isinstance(syn, list):
            if len(aff) != len(syn):
                out.append(
                    "$.normalisation.brain_extraction: affine_iterations and syn_iterations "
                    "differ in length"
                )
            if max(len(aff), len(syn)) > n_levels:
                out.append(
                    "$.normalisation.brain_extraction: more levels than shrink_factors "
                    f"({n_levels})"
                )
    return out


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@cache
def _species_cached(path: str, sha256: str) -> tuple[str, Any, tuple[str, ...]]:
    """Parsed, default-filled species data of one file version (JSON text, errors)."""
    try:
        data = yaml.safe_load(Path(path).read_bytes())
    except yaml.YAMLError as exc:
        return "{}", {}, (f"{path}: YAML parse error: {exc}",)
    data = fill_defaults(_validator("species").schema, data)
    return json.dumps(data), data, tuple(_validation_errors("species", data, path))


def load_species_data(value: str | Path) -> tuple[dict[str, Any], ConfigFile]:
    """Load and validate one species definition (bundled name or YAML path).

    Returns:
        ``(data, record)``: the default-filled definition (a fresh copy) and its
        :class:`ConfigFile` (layer ``species``, the definition's ``name``).

    Raises:
        ConfigError: Not found, unparsable or invalid (every error listed).
    """
    path = resolve_species_path(value)
    raw = path.read_bytes()
    text, data, errors = _species_cached(str(path), _sha256(raw))
    if errors:
        raise ConfigError("invalid configuration:\n" + "\n".join(errors))
    name = data.get("name") if isinstance(data, dict) else None
    return json.loads(text), ConfigFile("species", str(path), _sha256(raw), name=name)


def default_settings() -> dict[str, Any]:
    """The built-in settings: every schema default (a fresh copy)."""
    return fill_defaults(_validator("settings").schema, {})


def _read_config_file(config: str | Path) -> tuple[Any, ConfigFile]:
    """Parse the ``--config`` JSON file (an empty file is ``{}``) and record it."""
    path = Path(config)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    path = path.resolve()
    raw = path.read_bytes()
    record = ConfigFile("config", str(path), _sha256(raw))
    text = raw.decode("utf-8-sig", errors="replace")
    try:
        data = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid configuration:\n{path}: JSON parse error: {exc}") from None
    return data, record


def load_settings(config: str | Path | None = None) -> tuple[dict[str, Any], ConfigFile | None]:
    """The settings of ``--config FILE.json`` over the schema defaults, validated.

    An empty file (or only whitespace) sets nothing, as ``{}``. ``petref.window_min``
    without ``petref.strategy`` implies ``twa-window`` (as ``--twa-window`` does); with a
    strategy given the window is kept and unused unless it is ``twa-window`` (a run's
    ``logs/settings-<sha256>.json`` has both keys and loads back unchanged). The file's ``species``
    group (:data:`SPECIES_GROUP`) is not a setting and is left out
    (:func:`load_species_patch`).

    Returns:
        ``(settings, record)``; ``record`` is None without a file.

    Raises:
        ConfigError: The file is missing, is not JSON, or fails validation (every error,
            with the file and the JSON path of the key).
    """
    if config is None:
        return default_settings(), None
    data, record = _read_config_file(config)
    if isinstance(data, dict):
        data.pop(SPECIES_GROUP, None)
        petref = data.get("petref")
        if isinstance(petref, dict) and "window_min" in petref and "strategy" not in petref:
            # A window without a strategy means twa-window (as --twa-window does). With
            # a strategy given the window is kept as is (unused unless twa-window), so a
            # run's own logs/settings-<sha>.json, which has both keys, loads unchanged.
            data["petref"] = {**petref, "strategy": "twa-window"}
    data = fill_defaults(_validator("settings").schema, data)
    errors = _validation_errors("settings", data, record.path)
    if errors:
        raise ConfigError("invalid configuration:\n" + "\n".join(errors))
    return data, record


def load_species_patch(config: str | Path | None = None) -> dict[str, Any]:
    """The ``species`` group of the ``--config`` file (``{}`` without a file or a group).

    Validated only as a mapping here: it is checked against the species schema once it is
    merged onto a species definition (:meth:`MonkeybizConfig.with_species`).

    Raises:
        ConfigError: The file is missing or not JSON, or the group is not an object.
    """
    if config is None:
        return {}
    data, record = _read_config_file(config)
    patch = data.get(SPECIES_GROUP, {}) if isinstance(data, dict) else {}
    if not isinstance(patch, dict):
        raise ConfigError(f"invalid configuration:\n{record.path}: $.{SPECIES_GROUP}: "
                          f"{patch!r} is not of type 'object'")  # fmt: skip
    return patch


def load_config(
    species: str | Path | None = None, config: str | Path | None = None
) -> MonkeybizConfig:
    """Load and validate the settings and (unless ``auto``) the species definition.

    Args:
        species: A bundled species name (``"cynomolgus"``), the path of a species YAML,
            or None / ``"auto"`` for no species yet (``--species auto``: each subject's
            comes from ``participants.tsv``, :meth:`MonkeybizConfig.with_species`).
        config: The ``--config`` JSON file, or None for the built-in settings. Its
            ``species`` group, if any, is merged onto the species definition.

    Returns:
        The validated, frozen :class:`MonkeybizConfig`.

    Raises:
        ConfigError: A file is missing, unparsable or invalid.
    """
    settings, record = load_settings(config)
    cfg = MonkeybizConfig(settings=ConfigNamespace(settings), config_file=record,
                          species_patch=ConfigNamespace(load_species_patch(config)))  # fmt: skip
    if species is None or (isinstance(species, str) and species == AUTO):
        return cfg
    return cfg.with_species(species)
