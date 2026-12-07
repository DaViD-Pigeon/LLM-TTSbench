"""Singing-voice presentation and compatibility with historical four-part annotations."""
VOICE_GENDERS = {"male": ("男声", "male singing voice"), "female": ("女声", "female singing voice")}
GENDER_FROM_PART = {"soprano": "female", "alto": "female", "tenor": "male", "bass": "male"}

PARTS = {
    "soprano": ("女高音", "soprano, a bright upper female singing timbre"),
    "alto": ("女低音", "alto, a fuller lower female singing timbre"),
    "tenor": ("男高音", "tenor, a brighter upper male singing timbre"),
    "bass": ("男低音", "bass, a deeper and weightier lower male singing timbre"),
}


def check_part(part):
    if not isinstance(part, str) or part not in PARTS:
        raise ValueError(f"Singing voice_part must be one of {', '.join(PARTS)}")
    return part


def check_gender(value):
    if not isinstance(value, str) or value not in VOICE_GENDERS:
        raise ValueError("SVS voice_gender must be male or female")
    return value


def target_voice_gender(fields):
    """Read the current target or migrate a published case's singer part."""
    gender = fields.get("voice_gender")
    part = fields.get("voice_part")
    if part is not None:
        old_gender = GENDER_FROM_PART[check_part(part)]
        if gender is not None and gender != old_gender:
            raise ValueError("Conflicting SVS voice_gender and voice_part")
        gender = old_gender
    return None if gender is None else check_gender(gender)
