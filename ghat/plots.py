"""Pictures: a map of blind stretches and an elevation / sight-distance profile."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OK_COLOR = "#8a8f98"      # grey road
BLIND_COLOR = "#d6402e"   # red = blind
HAIR_COLOR = "#1f5fbf"    # blue markers


def plot_map(df, hairpins, title, path):
    df = df.copy()
    df["x"] = df["x"] - df["x"].min()   # metres east of the western-most point
    df["y"] = df["y"] - df["y"].min()   # metres north of the southern-most point
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(df["x"], df["y"], color=OK_COLOR, lw=2, solid_capstyle="round", label="visible enough")
    b = df[df["blind"]]
    ax.scatter(b["x"], b["y"], s=14, color=BLIND_COLOR, zorder=3, label="blind spot")
    for _, h in hairpins.iterrows():
        i = (df["s_m"] - 0.5 * (h["s_start_m"] + h["s_end_m"])).abs().idxmin()
        ax.scatter(df["x"][i], df["y"][i], marker="D", s=60, color=HAIR_COLOR, zorder=4)
        ax.annotate(str(int(h["hairpin_id"])), (df["x"][i], df["y"][i]),
                    xytext=(6, 6), textcoords="offset points", fontsize=9, color=HAIR_COLOR)
    ax.scatter([], [], marker="D", color=HAIR_COLOR, label="hairpin (numbered)")
    ax.set_aspect("equal")
    ax.set_xlabel("metres east")
    ax.set_ylabel("metres north")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_profile(df, title, path):
    has_z = np.all(np.isfinite(df["z_m"]))
    fig, axes = plt.subplots(2 if has_z else 1, 1, figsize=(11, 7 if has_z else 4.5),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    s = df["s_m"]
    ax = axes[-1]
    ax.plot(s, df["asd_fwd_m"], color="#2a7f62", lw=1.2, label="visible distance, going up (increasing s)")
    ax.plot(s, df["asd_bwd_m"], color="#b07a1a", lw=1.2, label="visible distance, going down")
    ax.plot(s, df["required_m"], color="#222222", lw=1.5, ls="--", label="required to stop (both vehicles)")
    ax.fill_between(s, 0, df["required_m"].max() * 1.05, where=df["blind"], color=BLIND_COLOR, alpha=0.15,
                    label="blind stretch")
    ax.set_ylabel("distance (m)")
    ax.set_xlabel("distance along road (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8, frameon=False)
    ax.grid(alpha=0.2)
    if has_z:
        axes[0].plot(s, df["z_m"], color="#444444")
        axes[0].set_ylabel("elevation (m)")
        axes[0].set_title(title)
        axes[0].grid(alpha=0.2)
    else:
        ax.set_title(title + "  (no elevation: bends only)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
