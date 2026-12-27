"""Check both implementations and export test examples for the viewer."""
import runpy
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    source = Path(__file__).parent
    example = runpy.run_path(str(source / "homes.py"))
    direct = runpy.run_path(str(source / "direct.py"))
    context = example["homes"].context
    data = context.get_X_test().copy()
    np.testing.assert_array_equal(data.index, direct["X_test"].index)
    np.testing.assert_array_equal(context.get_y_test(), direct["y_test"])
    np.testing.assert_array_equal(example["prices"], direct["prices"])
    print(f"Both scripts returned the same estimates for {len(data)} test rows.")
    data["pred"] = example["prices"]
    data["formatted"] = [f"${p:,.0f}" for p in example["prices"]]
    data["price"] = context.get_y_test()
    Path("holds.json").write_text(
        data.to_json(orient="records", double_precision=9), encoding="utf-8"
    )
