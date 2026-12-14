"""The fixed 2×2 study and its frozen inference controls."""

JOBS = ("I0", "I1", "I2", "I3")
ATTRIBUTE = ("I1", "I3")
GATE = ("I2", "I3")
FULL = {
    "I0": ("Full", "GeoOff", "AttentionOff", "EmbedOff"),
    "I1": ("Full", "SharedGamma", "GeoOff", "EmbedOff"),
    "I2": ("Full", "RawSupportGate", "NoInlierKernel", "UniformEnergyMatched", "GeoOff"),
    "I3": ("Full", "SharedGamma", "RawSupportGate", "SharedGammaAndRawSupportGate",
           "NoInlierKernel", "UniformEnergyMatched", "AttentionOff", "EmbedOff", "GeoOff"),
}


def arms(job, scope):
    return FULL[job] if scope == "full" else ("Full",)


def switches(job, epoch, arm):
    if arm not in FULL[job]:
        raise ValueError(f"Invalid intervention {job}/{arm}")
    joint = epoch > 1
    return dict(
        attention=joint and arm not in ("GeoOff", "AttentionOff"),
        embed=joint and arm not in ("GeoOff", "EmbedOff"),
        attribute=joint and job in ATTRIBUTE and arm not in ("SharedGamma", "SharedGammaAndRawSupportGate"),
        gate=joint and job in GATE and arm not in ("RawSupportGate", "SharedGammaAndRawSupportGate"),
        kernel=arm != "NoInlierKernel",
        uniform=arm == "UniformEnergyMatched",
    )
