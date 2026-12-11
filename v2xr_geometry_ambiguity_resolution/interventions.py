"""Frozen toggles apply only to the newly introduced first-scale paths."""

def arms(job, scope):
    if job == "G3" and scope == "full":
        return ("Full", "GeoOff", "NoCrossResolve", "CollapseBeforeFusion", "AttentionOff", "EmbedOff")
    if job == "G2" and scope == "full":
        return ("Full", "GeoOff")
    return ("Full",)


def switches(job, epoch, arm):
    enabled = job in ("G2", "G3") and epoch > 1 and arm != "GeoOff"
    return dict(attention=enabled and arm not in ("NoCrossResolve", "AttentionOff"),
                embed=enabled and arm != "EmbedOff", ego_only=arm=="NoCrossResolve",
                collapse=job=="G2" or arm=="CollapseBeforeFusion")
