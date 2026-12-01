"""Stable selection IDs, independent of scrolling and draw order."""


class AssetDragSelection:
    def __init__(self):
        self.groups = {}
        self.anchors = {}

    def contains(self, group, key):
        return key in self.groups.get(group, ())

    def select(self, group, ordered_keys, key, *, ctrl=False, shift=False):
        keys = tuple(dict.fromkeys(ordered_keys))
        if key not in keys:
            return
        selected = self.groups.setdefault(group, set())
        selected.intersection_update(keys)
        anchor = self.anchors.get(group)
        if shift and anchor in keys:
            low, high = sorted((keys.index(anchor), keys.index(key)))
            if not ctrl:
                selected.clear()
            selected.update(keys[low:high + 1])
        elif ctrl:
            selected.discard(key) if key in selected else selected.add(key)
            self.anchors[group] = key
        else:
            selected.clear()
            selected.add(key)
            self.anchors[group] = key

    def selected(self, group, ordered_keys):
        selected = self.groups.get(group, ())
        return tuple(key for key in ordered_keys if key in selected)
