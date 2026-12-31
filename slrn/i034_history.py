"""Opt-in historical screening of unused I-034e variants before strict panel checks."""

from slrn import i034e as e


def exclude_optional_history(panel, historical):
    """Drop a whole optional variant within a pair. Keep paired F6 arms together.

    Call before panel_fingerprints. The strict check must still run on all retained
    inputs. No historical or cross-pair exceptions for the primary design.
    """
    for c in panel["contexts"]:
        variants = c["variants"]
        drop = {
            name
            for name in e.OPTIONAL
            if name in variants
            and any(
                e.visible_fp(c["sides"][j], slots) in historical
                for sides in variants[name].values()
                for j, slots in enumerate(sides)
            )
        }
        if drop & {"F6_A", "F6_B"}:
            drop.update({"F6_A", "F6_B"}.intersection(variants))
            c["f6_eligible"] = False
        for name in sorted(drop):
            del variants[name]
            c["variant_exclusions"].append(
                {"pair": c["pair_id"], "variant": name, "reason": "historical collision"}
            )
    panel["variant_exclusions"] = [v for c in panel["contexts"] for v in c["variant_exclusions"]]
