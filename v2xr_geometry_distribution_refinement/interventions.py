"""Only first-scale geometry inference paths are switchable."""
JOBS = ("H0", "H1", "H2", "H3")
FULL = {
    "H0": ("Full", "GeometryDiagnostics"),
    "H1": ("Full", "GeoOff", "AttentionOff", "EmbedOff"),
    "H2": ("Full", "GeoOff", "AttentionOff", "EmbedOff", "CollapseBeforeFusion",
           "NoCrossResolve", "SpectrumOff"),
    "H3": ("Full", "AttentionOff", "CollapseBeforeFusion"),
}


def arms(job, scope):
    return FULL[job] if scope == "full" else ("Full",)


def response_control(job):
    """Compare Full with all of this group's detection geometry disabled."""
    return {"H0": None, "H1": "GeoOff", "H2": "GeoOff", "H3": "AttentionOff"}[job]


def switches(job, epoch, arm):
    if arm not in FULL[job]:
        raise ValueError(f"Invalid intervention {job}/{arm}")
    joint = epoch > 1 and arm != "GeoOff"
    return dict(
        attention=joint and job != "H0" and arm not in ("NoCrossResolve", "AttentionOff"),
        embed=joint and job in ("H1", "H2") and arm != "EmbedOff",
        ego_only=arm == "NoCrossResolve",
        collapse=job == "H1" or arm == "CollapseBeforeFusion",
        spectrum=arm != "SpectrumOff",
    )
