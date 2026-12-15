"""Episode-local object names and references. Identity grants no contact permission."""

import re
from collections.abc import Mapping

_ID = re.compile(r"o[0-9]+")
_ANCHORS = {"@left", "@right"}


class SceneInputError(ValueError):
    """A catalog or camera argument failed before any physical operation."""


def _key(name):
    return re.sub(r"[\s_-]+", "", name).casefold()


def _plain(name):
    return (
        isinstance(name, str)
        and bool(_key(name))
        and not any(c in name for c in "@/\\")
        and all(c.isprintable() or c.isspace() for c in name)
    )


class SceneCatalog:
    def __init__(self, entities):
        self.entities = entities
        self.aliases = {}

    def _index(self):
        # SceneMemory can register objects directly between calls.
        index = {_key(oid): oid for oid in self.entities.values()}
        for names in (self.entities, self.aliases):
            for name, oid in names.items():
                key = _key(name)
                if index.setdefault(key, oid) != oid:
                    index[key] = None  # Ambiguous legacy spelling. Require an ID.
        return index

    def declare(self, names=(), *, aliases=None):
        """Validate the whole batch before publishing any names or allocating IDs."""
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list | tuple):
            raise ValueError("Pass an object name or a list of names.")
        if aliases is None:
            aliases = {}
        if not isinstance(aliases, Mapping):
            raise ValueError("Map each alias to a declared name or ID.")

        index = self._index()
        serial = max((int(oid[1:]) for oid in self.entities.values()), default=0)
        new, extra = {}, {}
        for name in names:
            if not _plain(name):
                raise ValueError("Use a nonempty object name without @ or slashes.")
            key = _key(name)
            if key in index:
                if index[key] is None:
                    raise ValueError("Ambiguous object name. Use its ID.")
                continue
            if _ID.fullmatch(key):
                raise ValueError("Use an existing ID or declare a descriptive name.")
            serial += 1
            oid = f"O{serial}"
            index[key] = index[_key(oid)] = new[name.strip()] = oid

        # Alias targets must resolve independently of mapping iteration order.
        known = index.copy()
        for alias, target in aliases.items():
            if not _plain(alias) or _ID.fullmatch(_key(alias)):
                raise ValueError("Use a nonempty alias without IDs, @ or slashes.")
            oid = known.get(_key(target)) if _plain(target) else None
            if not oid:
                raise ValueError(f"Declare the target of alias {alias!r} first.")
            key = _key(alias)
            if key in index:
                if index[key] != oid:
                    raise ValueError(f"Alias {alias!r} is taken. Choose a distinct name.")
                continue
            index[key] = extra[alias.strip()] = oid

        self.entities.update(new)
        self.aliases.update(extra)
        return self.entities.copy()

    def lookup(self, name, *, part=False):
        """Resolve an optional single part suffix to its parent object."""
        if part and isinstance(name, str) and "/" in name:
            name, suffix = name.split("/", 1)
            if not _plain(suffix):
                return None
        return self._index().get(_key(name)) if _plain(name) else None

    @staticmethod
    def arm_anchor(name):
        """Arm references are relation endpoints, never physical object IDs."""
        key = name.strip().casefold() if isinstance(name, str) else None
        return key if key in _ANCHORS else None

    def resolve_refs(self, refs):
        """Resolve references without adding objects or interpreting predicates."""
        if not self.entities:
            raise ValueError("Declare scene objects before referencing them.")
        if not isinstance(refs, list) or not refs:
            raise ValueError("Pass a nonempty list of object references.")
        index = self._index()

        def resolve(name):
            if anchor := self.arm_anchor(name):
                return anchor
            if not _plain(name) or not (oid := index.get(_key(name))):
                raise ValueError(f"Unknown object {name!r}. Use a declared name or ID.")
            return oid

        result = []
        for ref in refs:
            if isinstance(ref, str):
                item = resolve(ref)
            elif isinstance(ref, list | tuple) and len(ref) == 3:
                first, predicate, second = ref
                if not isinstance(predicate, str) or not predicate.strip():
                    raise ValueError("Use a nonempty relation description.")
                item = [resolve(first), predicate.strip(), resolve(second)]
            else:
                raise ValueError("Use a name, ID or [object, relation, object].")
            if item not in result:
                result.append(item)
        return result
