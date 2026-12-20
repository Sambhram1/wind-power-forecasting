"""Build the Review 2 deck on the Phase 1 template.

python -m windcast.slides <phase1.pptx> <output.pptx>
"""
import copy
import sys

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

from windcast.config import RESULTS, ROOT

INK, NAVY = RGBColor(0x26, 0x26, 0x26), RGBColor(0x14, 0x2B, 0x4D)
FONT = "Times New Roman"
FIGS = RESULTS / "figures"


def style(run, size, bold=False, color=INK):
    run.font.name, run.font.size, run.font.bold, run.font.color.rgb = FONT, Pt(size), bold, color


def text(slide, items, left, top, width, height, size=18, gap=8):
    """items: strings, or (bold lead, rest) pairs."""
    frame = slide.shapes.add_textbox(*map(Inches, (left, top, width, height))).text_frame
    frame.word_wrap = True
    for i, item in enumerate(items):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.space_after = Pt(gap)
        lead, rest = item if isinstance(item, tuple) else ("", item)
        if lead:
            style(p.add_run(), size, True, NAVY)
            p.runs[0].text = lead + " "
        style(p.add_run(), size)
        p.runs[-1].text = rest


def picture(slide, path, left, top, width, height, alt):
    """Fit inside the box, centred, keeping the aspect ratio."""
    w, h = Image.open(path).size
    scale = min(width / w, height / h)
    w, h = w * scale, h * scale
    pic = slide.shapes.add_picture(str(path), Inches(left + (width - w) / 2),
                                   Inches(top + (height - h) / 2), Inches(w), Inches(h))
    pic._element.nvPicPr.cNvPr.set("descr", alt)


def table(slide, rows, left, top, widths, row_height=0.4, size=14):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top),
                                   Inches(sum(widths)), Inches(row_height * len(rows)))
    for c, w in enumerate(widths):
        shape.table.columns[c].width = Inches(w)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = shape.table.cell(r, c)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else RGBColor(255, 255, 255) if r % 2 else RGBColor(0xEA, 0xF1, 0xFA)
            run = cell.text_frame.paragraphs[0].add_run()
            run.text = value
            style(run, size, r == 0, RGBColor(255, 255, 255) if r == 0 else INK)


def set_text(shape, value):
    """Replace text, keeping the first run's formatting."""
    runs = shape.text_frame.paragraphs[0].runs
    runs[0].text = value
    for run in runs[1:]:
        run.text = ""


def set_title(slide, value):
    title = slide.shapes.title
    set_text(title, value)
    title.text_frame.paragraphs[0].runs[0].font.size = Pt(32)
    title.left, title.top, title.width, title.height = map(Inches, (0.7, 0.35, 11.2, 0.95))


def new_slide(prs, model, title, notes):
    slide = prs.slides.add_slide(model.slide_layout)
    for shape in list(slide.shapes):
        shape._element.getparent().remove(shape._element)
    for shape in model.shapes:
        if shape.name.startswith("TextBox"):
            continue
        element = copy.deepcopy(shape._element)
        for node in element.iter():
            for key, rid in list(node.attrib.items()):
                if key.endswith("}embed") or key.endswith("}link"):
                    node.set(key, slide.part.relate_to(model.part.related_part(rid),
                                                       model.part.rels[rid].reltype))
        slide.shapes._spTree.append(element)
    set_title(slide, title)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def build(source, output):
    prs = Presentation(source)
    original = list(prs.slides)
    model = original[2]

    def new(title, notes):
        return new_slide(prs, model, title, notes)

    m = pd.read_csv(RESULTS / "models_test.csv").set_index(["model", "horizon_h"])
    a = pd.read_csv(RESULTS / "ablation_test.csv").set_index(["model", "horizon_h"])["NRMSE_%"]

    def score(name, h, column="NRMSE_%"):
        return m.loc[(name, h), column]

    cover, contents, diagram = original[0], original[1], original[4]
    for shape in cover.shapes:
        if shape.has_text_frame and "Review" in shape.text_frame.text:
            set_text(shape, "Mini Project Presentation : Review:- 2")
    body = next(s for s in contents.shapes if s.name == "TextBox 7").text_frame
    for p, item in zip(body.paragraphs, ["Problem Statement and Progress", "Dataset", "Methodology and Models",
                                         "Results", "Effect of Data Leakage", "MATLAB Simulation",
                                         "Limitations, Conclusion and References"]):
        p.runs[0].text = item
        for run in p.runs[1:]:
            run.text = ""
    order = [cover, contents]

    s = new("Problem Statement and Progress", "Phase 1 was the plan. Phase 2 is the working system. Be open that EMD and pressure were dropped.")
    text(s, [("Question:", "do multi-resolution features predict wind power better than raw features?"),
             ("Dataset:", "four years of real 10-minute turbine data, cleaned and time-aligned."),
             ("Decomposition:", "Butterworth filters, FFT, db4 wavelet and VMD."),
             ("Models:", "persistence baseline, seven forecasting models and an ensemble."),
             ("Evaluation:", "2021 held out as the test year, with an ablation study."),
             ("MATLAB:", "a live simulation of the turbine and its forecast."),
             ("Changed from Phase 1:", "air pressure was not used, and VMD was used instead of EMD.")],
         0.8, 1.6, 11.6, 5, 20, 12)
    order.append(s)

    s = new("Dataset: Four Years from a Real Turbine", "The power curve rises roughly with the cube of wind speed, then is held flat at rated power by pitch control.")
    table(s, [["Item", "Detail"], ["Site", "Kelmarsh wind farm, UK, Turbine 1"], ["Machine", "Senvion MM92, 2050 kW"],
              ["Interval", "10 minutes"], ["Signals", "Power, wind speed, direction, temperature"],
              ["Training", "2018-19: 32,166 forecasts"], ["Validation", "2020: 7,897 forecasts"],
              ["Test", "2021: 7,816 forecasts"]], 0.7, 1.75, [1.4, 4.2], 0.52)
    picture(s, FIGS / "6_power_curve.png", 6.6, 1.5, 6.2, 4.9, "Measured power against wind speed with the median power curve")
    order.append(s)
    order.append(diagram)
    set_title(diagram, "Methodology")
    box = next(x for x in diagram.shapes if x.name == "TextBox 23")
    box._element.getparent().remove(box._element)
    text(diagram, [("Input:", "the last 43 hours (256 readings) before each forecast."),
                   ("Output:", "power from 10 minutes to 6 hours ahead."),
                   ("No leakage:", "each decomposition sees only past readings. Automated tests check this."),
                   ("Selection:", "all choices were made on 2020. The 2021 data was used only for the final score.")],
         0.7, 4.0, 11.9, 2.7, 18, 8)

    s = new("Wavelets Split Power into Time Scales", "Four of the six db4 wavelet components are shown. The 2.7-5 h and 40-80 min bands are left out for space. All six add back to the original signal.")
    picture(s, FIGS / "7_wavelet_components.png", 0.7, 1.35, 7.9, 5.4, "One input window and four of its wavelet components")
    text(s, [("Slow trend:", "weather systems passing over many hours."), ("Middle bands:", "changes over a few hours."),
             ("Fast band:", "gusts, which are very hard to predict."),
             ("Features:", "latest value, recent change and strength of each band.")], 8.9, 1.9, 3.9, 4.5, 18, 14)
    order.append(s)

    s = new("Models Compared", "Chronos-2 was used zero-shot: it was never trained on this turbine.")
    table(s, [["Model", "Type", "Why it is included"],
              ["Persistence", "Baseline", "Assumes no change; every model must beat it"],
              ["Linear AR", "Linear", "Classical model on past power only"],
              ["Ridge", "Linear", "Simple model with all features"],
              ["Random Forest, XGBoost", "Tree ensembles", "Strong standard models from the Phase 1 plan"],
              ["LightGBM", "Boosted trees", "Main model, used for the ablation study"],
              ["LSTM", "Deep learning", "Common in the wind power literature"],
              ["Chronos-2", "Pretrained transformer", "Recent open-source forecasting model, no training"],
              ["Ensemble", "Weighted average", "Combines models, weights set on 2020 data"]],
          0.8, 1.6, [3.1, 2.7, 5.9], 0.53, 16)
    order.append(s)

    s = new("Forecasts Follow Real Power", "This is a typical week: its 1-hour error is the closest to the median week of 2021. It was not hand-picked.")
    picture(s, FIGS / "1_forecast_vs_actual.png", 0.7, 1.5, 11.9, 4.8, "Actual and forecast power for a typical test week, 1 and 6 hours ahead")
    text(s, ["A typical test week, chosen by its median error. Forecasts are close at 1 hour and smoother and less certain at 6 hours."], 0.8, 6.3, 11.8, 0.6, 16)
    order.append(s)

    s = new("Ensemble Has the Lowest RMSE",
            "Compared with persistence. The 95% intervals are 5.9 to 8.1% at 1 hour and 9.4 to 14.2% at 6 hours. If asked about NMAE: it is not better than persistence, because the models were trained to minimise squared error.")
    picture(s, FIGS / "2_model_comparison.png", 0.7, 1.5, 11.9, 4.25, "NRMSE of every model at 1 and 6 hours ahead")
    text(s, [f"RMSE is {score('Ensemble', 1, 'skill_vs_persistence_%'):.0f}% lower than persistence at 1 hour and {score('Ensemble', 6, 'skill_vs_persistence_%'):.0f}% lower at 6 hours. R² is {score('Ensemble', 1, 'R2'):.3f} and {score('Ensemble', 6, 'R2'):.3f}.",
             f"On mean absolute error, the ensemble only matches persistence (NMAE {score('Ensemble', 1, 'NMAE_%'):.2f}% against {score('Persistence', 1, 'NMAE_%'):.2f}% at 1 hour). Its gain is in avoiding large errors."],
         0.8, 5.75, 11.8, 1.1, 16, 4)
    order.append(s)

    s = new("The Gain Grows with Forecast Distance", "Persistence is hard to beat at 10 minutes because power barely changes. The model becomes more useful further ahead.")
    picture(s, FIGS / "3_error_vs_horizon.png", 0.7, 1.4, 7.9, 5.2, "NRMSE against hours ahead for persistence, linear AR and the ensemble")
    table(s, [["Hours ahead", "RMSE gain over persistence"]] +
          [[label, f"{score('Ensemble', h, 'skill_vs_persistence_%'):.1f}%"] for label, h in
           (("10 min", .167), ("1 h", 1), ("2 h", 2), ("4 h", 4), ("6 h", 6))], 8.9, 2.1, [1.4, 2.4], 0.55, 16)
    order.append(s)

    s = new("Multi-Resolution Features Gave No Clear Gain", "This directly answers the problem statement. Lags and rolling averages already carry most of the same information. Wavelets had a small gain at 4 hours only: 0.46%, interval 0.09 to 0.88%.")
    picture(s, FIGS / "4_ablation.png", 0.7, 1.5, 11.9, 4.1, "Change in RMSE from adding each feature group, with 95 percent intervals")
    text(s, [("Reading the graph:", "right of zero means the added features helped. Orange means they clearly hurt."),
             ("Finding:", "at 1 and 6 hours, every change is below 1% and none is a clear improvement.")], 0.8, 5.65, 11.8, 1.2, 17, 4)
    order.append(s)

    s = new("Leakage Can Make Wavelets Look Far Better", "The orange result is deliberately wrong. Filtering the whole series mixes future readings into past features. It is impossible in real operation.")
    picture(s, FIGS / "5_leakage.png", 0.7, 1.5, 11.9, 3.5, "NRMSE with raw, valid wavelet and leaking wavelet features")
    valid, leaky = a[("+ Wavelet", 1)], a[("LEAKY wavelet (invalid)", 1)]
    text(s, [("Test:", "we applied the wavelet to the whole series at once, a known mistake in published work."),
             ("Effect:", f"1-hour error appears to fall from {valid:.2f}% to {leaky:.2f}%, a false {100 * (1 - leaky / valid):.0f}% improvement."),
             ("Lesson:", "decomposition must use only data available when the forecast is made.")], 0.8, 5.0, 11.8, 1.8, 18, 6)
    order.append(s)

    s = new("MATLAB Simulation", "Run wind_sim in MATLAB. The model here is a ridge regression trained inside MATLAB, not the ensemble. Blade speed is illustrative.")
    picture(s, ROOT / "matlab" / "wind_sim_preview.png", 0.5, 1.35, 8.9, 5.3, "MATLAB dashboard with turbine, forecast, power curve, wavelet bands and running error")
    text(s, ["Replays a week of real 2021 data.", "Trains its own ridge regression model in MATLAB.",
             ("1 h NRMSE:", "11.83%, against 12.58% for persistence."),
             ("6 h NRMSE:", "20.38%, against 22.11% for persistence.")], 9.6, 1.9, 3.3, 4.6, 17, 14)
    order.append(s)

    s = new("Limitations and Future Work", "The most valuable next step is weather forecast data.")
    table(s, [["Limitation", "Next step"],
              ["Only past turbine readings are used, so sudden changes are missed", "Add numerical weather forecasts"],
              ["One turbine at one UK site", "Test on other turbines and an Indian site"],
              ["No gain in mean absolute error over persistence", "Train models directly on absolute error"],
              ["Fixed wavelet and VMD settings", "Adaptive decomposition in the major project"]],
          0.8, 1.8, [6.2, 5.5], 0.8, 18)
    order.append(s)

    s = new("Conclusion", "End on the answer to the problem statement.")
    text(s, [("Working system:", "four years of real data, tested forecasts and a MATLAB simulation."),
             ("Accuracy:", f"the ensemble cuts RMSE by {score('Ensemble', 1, 'skill_vs_persistence_%'):.0f}% at 1 hour and {score('Ensemble', 6, 'skill_vs_persistence_%'):.0f}% at 6 hours compared with persistence."),
             ("Answer to our question:", "for this turbine, filters, wavelets and VMD gave no clear gain over good raw features."),
             ("Why it matters:", "with leakage, the same wavelet method looked almost twice as accurate. Careful testing is essential."),
             ("Major project:", "weather forecasts and adaptive decomposition.")], 0.8, 1.7, 11.6, 4.8, 20, 16)
    order.append(s)

    s = new("References", "The Phase 1 literature review has the ten wind forecasting papers.")
    text(s, ["Kelmarsh wind farm data, Zenodo, record 16807551, CC-BY-4.0.",
             "Chronos-2: From Univariate to Universal Forecasting, arXiv:2510.15821, 2025.",
             "Revisiting the Efficacy of Signal Decomposition in AI-based Time Series Prediction, arXiv:2405.06986, 2024.",
             "VMDNet: Temporal Leakage-Free Variational Mode Decomposition for Electricity Demand Forecasting, arXiv:2509.15394, 2025.",
             "Software: LightGBM, XGBoost, scikit-learn, PyTorch, PyWavelets, MATLAB R2026b.",
             "Wind forecasting papers 1 to 10: see the Review 1 literature survey."], 0.8, 1.7, 11.6, 4.8, 18, 12)
    order.append(s)

    keep_only(prs, order)
    prs.save(output)


def stat(slide, value, label, left, top, width=2.6):
    frame = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(1.4)).text_frame
    frame.word_wrap = True
    style(frame.paragraphs[0].add_run(), 44, True, RGBColor(0x25, 0x7D, 0xE0))
    frame.paragraphs[0].runs[0].text = value
    p = frame.add_paragraph()
    style(p.add_run(), 15)
    p.runs[0].text = label


def keep_only(prs, order):
    ids = prs.slides._sldIdLst
    entries = {prs.part.related_part(e.rId).slide.slide_id: e for e in list(ids)}
    keep = [entries[s.slide_id] for s in order]
    for e in list(ids):
        ids.remove(e)
        if e not in keep:
            prs.part.drop_rel(e.rId)
    for e in keep:
        ids.append(e)


def build_short(source, output):
    """Six slides for a 7-minute slot: what we did, results, inferences."""
    prs = Presentation(source)
    original = list(prs.slides)
    cover, model, diagram = original[0], original[2], original[4]
    m = pd.read_csv(RESULTS / "models_test.csv").set_index(["model", "horizon_h"])
    a = pd.read_csv(RESULTS / "ablation_test.csv").set_index(["model", "horizon_h"])["NRMSE_%"]
    gain1, gain6 = (m.loc[("Ensemble", h), "skill_vs_persistence_%"] for h in (1, 6))
    valid, leaky = a[("+ Wavelet", 1)], a[("LEAKY wavelet (invalid)", 1)]
    for shape in cover.shapes:
        if shape.has_text_frame and "Review" in shape.text_frame.text:
            set_text(shape, "Mini Project Presentation : Review:- 2")
    cover.notes_slide.notes_text_frame.text = (
        "Good morning. We are Batch 5. Our project predicts how much electricity a wind turbine "
        "will produce over the next few hours. Grid operators need this to plan ahead, because wind "
        "keeps changing.")

    set_title(diagram, "What We Did")
    box = next(x for x in diagram.shapes if x.name == "TextBox 23")
    box._element.getparent().remove(box._element)
    text(diagram, [("Data:", "four years of real readings from a 2 MW turbine in the UK, every 10 minutes."),
                   ("Question:", "does splitting the wind signal into slow and fast parts improve the forecast?"),
                   ("Fair test:", "learned from 2018-19, fine-tuned on 2020, then tested on 2021, a year the models never saw."),
                   ("Compared:", "seven forecasting methods, from simple to advanced, against a 'no change' guess.")],
         0.7, 4.0, 11.9, 2.7, 18, 8)
    diagram.notes_slide.notes_text_frame.text = (
        "We used four years of real data from one wind turbine. Our question was simple: if we split "
        "the wind signal into slow changes and quick gusts, do we predict better? To keep it fair, we "
        "trained on older years and tested only on 2021, which the models never saw. We compared seven "
        "methods against the simplest guess, that power stays the same.")

    s = new_slide(prs, model, "Result 1: Our Forecasts Follow Real Power",
                  f"This is a normal week from 2021. The black line is what the turbine really produced, the "
                  f"blue line is our forecast. One hour ahead we are very close. Six hours ahead we are less "
                  f"sure, which the shaded band shows. Overall our errors are {gain1:.0f}% smaller than the "
                  f"simple guess one hour ahead, and {gain6:.0f}% smaller six hours ahead.")
    picture(s, FIGS / "1_forecast_vs_actual.png", 0.5, 1.5, 9.0, 5.2, "Actual and forecast power for a typical test week")
    stat(s, f"{gain1:.0f}%", "smaller error than the simple guess, 1 hour ahead", 9.8, 1.9)
    stat(s, f"{gain6:.0f}%", "smaller error, 6 hours ahead", 9.8, 3.6)
    stat(s, "2021", "test year, never seen in training", 9.8, 5.1)

    s = new_slide(prs, model, "Result 2: Combining Models Works Best",
                  "Here every method is scored, and shorter bars are better. The grey bar at the bottom is the "
                  "simple guess. Every method beats it. Our best result came from combining several models, "
                  "shown in blue. A large ready-made AI model, Chronos-2, did not beat our trained models.")
    picture(s, FIGS / "2_model_comparison.png", 0.7, 1.5, 11.9, 4.4, "Error of every model at 1 and 6 hours ahead")
    text(s, [("Outcome:", "the combined model was the most accurate. A large ready-made AI model was not."),
             ("Shorter bars are better.", "Error is shown as a percentage of the turbine's full power.")],
         0.8, 5.9, 11.8, 1.0, 16, 4)

    s = new_slide(prs, model, "Result 3: Splitting the Signal Did Not Help",
                  f"This is our most important finding. When we tested fairly, splitting the signal into slow and "
                  f"fast parts gave no clear improvement. But when we made a common mistake on purpose, and let "
                  f"the method see future data, the error dropped from {valid:.1f}% to {leaky:.1f}%. That looks "
                  f"amazing, but it is false. In real life you cannot see the future. So some big improvements "
                  f"reported in papers may come from this mistake.")
    picture(s, FIGS / "5_leakage.png", 0.7, 1.5, 11.9, 3.5, "Error with fair and with future-leaking wavelet features")
    text(s, [("Tested fairly:", "using only past data, the split gave no clear gain (blue against grey)."),
             ("Common mistake:", f"letting the method see future data makes the error look {100 * (1 - leaky / valid):.0f}% smaller (orange). That gain is false."),
             ("So:", "always test with information available at the time of the forecast.")], 0.8, 5.05, 11.8, 1.8, 17, 5)

    s = new_slide(prs, model, "Inferences",
                  "To conclude, three things. First, our forecasts are useful and clearly better than the simple "
                  "guess. Second, for this turbine, splitting the signal did not help. Third, testing honestly "
                  "matters more than using a fancy method. Next we want to add weather forecasts. We also built a "
                  "live app and a MATLAB simulation, which we can show you now. Thank you.")
    text(s, [("1.", f"Our forecasts beat the simple guess: {gain1:.0f}% smaller error at 1 hour and {gain6:.0f}% at 6 hours."),
             ("2.", "Splitting the signal into time scales gave no clear gain for this turbine."),
             ("3.", "A common testing mistake can make results look almost twice as good. Honest testing matters most."),
             ("Next:", "add weather forecasts, which should help most with sudden changes."),
             ("Live demo:", "interactive forecasting app and MATLAB simulation.")], 0.8, 1.8, 11.6, 4.8, 22, 18)
    order = [cover, diagram] + list(prs.slides)[-4:]
    keep_only(prs, order)
    prs.save(output)


if __name__ == "__main__":
    {"long": build, "short": build_short}[sys.argv[1]](*sys.argv[2:4])
