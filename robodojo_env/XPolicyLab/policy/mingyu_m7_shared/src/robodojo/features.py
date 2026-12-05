"""Per-episode switches for the policy-facing RoboDojo features."""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class PolicyFeatures:
    opening_images: bool = True
    same_cell_checks: bool = True
    other_wrist: bool = True
    move_both: bool = True
    step_budget: bool = True
    auto_end: bool = False
    demo_brief: bool = False
    observer_arm: bool = False
    image_manager: bool = False

    @classmethod
    def from_mapping(cls, values=None):
        values = {} if values is None else values
        names = {field.name for field in fields(cls)}
        if not isinstance(values, dict) or values.keys() - names:
            raise ValueError("Unknown policy feature")
        if any(type(value) is not bool for value in values.values()):
            raise ValueError("Policy feature switches must be booleans")
        return cls(**values)

    def hides_method(self, name):
        return (name == "other_wrist" and not self.other_wrist
                or name == "move_both" and not self.move_both
                or name == "budget" and not self.step_budget)


DEFAULT_FEATURES = PolicyFeatures()
