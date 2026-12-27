"""Plot the first five misclassified eights from the quickstart."""

import matplotlib.pyplot as plt
from digits import X_test, errors
from matplotlib.colors import LinearSegmentedColormap

examples = errors.query("digit == 8").head(5)
if examples.empty:
    raise SystemExit("This run classified every 8 correctly.")

ink = LinearSegmentedColormap.from_list("ink", ["#112136", "#2372cf", "#69ffdb"])
fig = plt.figure(figsize=(12, 3.9), facecolor="#070e1a")
fig.text(
    0.045,
    0.825,
    "When the forest misreads an 8",
    fontsize=23,
    weight="bold",
    color="#f8fbff",
)
fig.text(
    0.955,
    0.835,
    "Bayaml  /  Test predictions",
    ha="right",
    fontsize=14,
    color="#93b8dd",
)

# Each feature is a pixel intensity on a scale from 0 to 16.
for position, (index, row) in enumerate(examples.iterrows()):
    x = 0.12 + 0.19 * position
    ax = fig.add_axes([x - 0.075, 0.28, 0.15, 0.46])
    ax.imshow(
        X_test.loc[index].to_numpy().reshape(8, 8),
        cmap=ink,
        vmin=0,
        vmax=16,
        interpolation="nearest",
    )
    ax.set_axis_off()
    fig.text(
        x,
        0.16,
        f"Predicted  {row['predicted']}",
        ha="center",
        weight="bold",
        fontsize=14,
        color="#f8fbff",
    )
    fig.text(x, 0.073, f"Row {index}", ha="center", fontsize=12, color="#a7bed4")
fig.savefig("digits.png", dpi=160)
