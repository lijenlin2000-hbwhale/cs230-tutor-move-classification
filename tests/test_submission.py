"""Model-free checks of released identities, table values and artists sent to PDF."""
import copy
import math
import json
import unittest
from statistics import mean

from matplotlib import pyplot as plt
import render
import verify


class SubmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results, cls.held, cls.contrasts = verify.load_verified()

    def test_counts_and_class_order(self):
        cell = copy.deepcopy(self.results["dev", "E1", 42])
        cell["label_order"].reverse()
        with self.assertRaisesRegex(ValueError, "schema"):
            verify.check_cell(cell, "dev")
        cell = copy.deepcopy(self.results["test", "E2", 42])
        cell["confusion"][0][1] += 1
        with self.assertRaisesRegex(ValueError, "support"):
            verify.check_cell(cell, "test")

    def test_corrupt_contrasts_and_donor_summary(self):
        rows = copy.deepcopy(self.contrasts)
        rows[0]["delta"] = str(-float(rows[0]["delta"]))
        with self.assertRaises(ValueError):
            verify.check_contrasts(self.held, rows)
        with self.assertRaises(ValueError):
            verify.check_contrasts(self.held, self.contrasts[:-1])
        donor = copy.deepcopy(self.held["donor"])
        donor["tiers"]["fallback"] = 1
        with self.assertRaises(ValueError):
            verify.check_donor(donor)

    def test_main_table_against_index(self):
        rows = verify.read_csv("cells.csv")
        output = render.main_table(self.results).splitlines()
        for model in verify.MODELS:
            expected = []
            for split in ("dev", "test"):
                subset = [r for r in rows if r["condition"] == model and r["split"] == split]
                for metric in (("macro_f1",) if split == "dev" else ("macro_f1", "accuracy")):
                    scores = [float(r[metric]) for r in subset]
                    avg = sum(scores)/len(scores)
                    if len(scores) == 1:
                        expected.append(f"{avg:.6f}")
                    else:
                        sd = math.sqrt(sum((x - avg)**2 for x in scores)/(len(scores)-1))
                        expected.append(rf"${avg:.6f} \pm {sd:.6f}$")
            self.assertIn(" & ".join([model, *expected]) + r" \\", output)

    def test_class_table(self):
        output = render.class_table(self.results).splitlines()
        for split, title in zip(("dev", "test"), render.NAMES):
            for model in verify.MODELS:
                cells = [v for (part, arm, _), v in self.results.items() if part == split and arm == model]
                expected = [f'{mean(v["per_class"][label]["f1"] for v in cells):.6f}' for label in verify.LABELS]
                self.assertIn(" & ".join([title, model, *expected]) + r" \\", output)

    def test_forest_and_supplement_against_original_interval_csv(self):
        fig = render.forest_figure(self.held)
        self.addCleanup(plt.close, fig)
        axis = fig.axes[0]
        csv = {(r["contrast"], int(r["seed"])): r for r in self.contrasts}
        lines = axis.lines[1:]  # First line is the zero reference.
        self.assertEqual(len(lines), 36)
        latex = render.paired_table(self.held).splitlines()
        for i, (first, second) in enumerate(verify.PAIRS):
            for j, seed in enumerate(verify.SEEDS):
                r = csv[first + " minus " + second, seed]
                interval, point = lines[6*i+2*j:6*i+2*j+2]
                self.assertEqual(list(interval.get_xdata()), [float(r["lower95"]), float(r["upper95"])])
                self.assertEqual(list(point.get_xdata()), [float(r["delta"])])
                self.assertAlmostEqual(point.get_ydata()[0], i + (j-1)*.21)
                vals = [f'${float(r[k]):+.6f}$' for k in ("delta","accuracy_delta","lower95","upper95")]
                self.assertIn(" & ".join([first + r" $-$ " + second, str(seed), *vals]) + r" \\", latex)

    def test_error_figure_directions_and_denominators(self):
        fig = render.error_figure(self.results)
        self.addCleanup(plt.close, fig)
        for i, ax in enumerate(fig.axes):
            for split, artist in zip(("dev", "test"), ax.lines, strict=True):
                expected = []
                for model in verify.MODELS:
                    rates = []
                    for (part, arm, _), v in self.results.items():
                        if (part, arm) == (split, model):
                            counts = v.get("confusion", v.get("confusion_matrix"))
                            rates.append(counts[i][1-i] / v["per_class"][verify.LABELS[i]]["support"])
                    expected.append(mean(rates))
                self.assertEqual(list(artist.get_xdata()), expected)

    def test_headlines(self):
        text = render.macros(self.held)
        primary = [float(r["delta"]) for r in self.contrasts if r["contrast"] == "E2 minus E2R-LM v2.1"]
        self.assertIn(r"\newcommand{\GPrimaryDelta}{" + f"{mean(primary):.6f}" + "}", text)
        self.assertIn(r"\newcommand{\GPrimaryPositiveSeeds}{1}", text)
        self.assertIn(r"\newcommand{\GPrimaryNegativeSeeds}{2}", text)
        self.assertIn(r"\newcommand{\GExactDonors}{2308}", text)

    def test_depth_and_architecture(self):
        probes = sorted(verify.read_csv("probe_metrics.csv"), key=lambda r: int(r["level"]))
        figure = render.depth_figure()
        self.addCleanup(plt.close, figure)
        line = figure.axes[0].lines[0]
        self.assertEqual(list(line.get_xdata()), list(range(13)))
        self.assertEqual(list(line.get_ydata()), [float(r["macro_f1"]) for r in probes])
        settings = json.loads((verify.ROOT / "configs/scientific-settings.json").read_bytes())
        self.assertEqual(settings["e0b-seed42"]["e0b"]["vectorizer_parameters"]["ngram_range"], [1, 1])
        self.assertFalse(settings["e4-seed42"]["gru"]["bidirectional"])
        arch = render.architecture(settings)
        self.addCleanup(plt.close, arch)
        text = " ".join(t.get_text() for t in arch.axes[0].texts)
        for label in ("768 → 256", "256 → 4", "1-layer GRU", "≤ 256", "E2R-LM v2.1", "E3-k4", "E1-P", "E1-L"):
            self.assertIn(label, text)

    def test_primary_finding_in_readme(self):
        readme = (verify.ROOT / "README.md").read_text()
        for split in ("dev", "test"):
            delta = mean(self.results[split,"E2",seed]["macro_f1"] -
                         self.results[split,"E2R-LM v2.1",seed]["macro_f1"] for seed in verify.SEEDS)
            self.assertIn(f"{delta:+.6f}".replace("-", "−"), readme)
