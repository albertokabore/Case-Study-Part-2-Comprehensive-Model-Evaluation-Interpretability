"""Appendix A: qualitative research instruments (designed, NOT fielded - no responses exist)."""
import pandas as pd


def add_instruments(rep, personas: list[dict]) -> None:
    rep.h("Appendix A. Qualitative research instruments (designed, not yet fielded)", 1)
    rep.p("The assignment asks for in-app surveys, post-purchase questionnaires, 20-30 user interviews, "
          "thematic analysis and sentiment analysis of open-ended answers. The Amazon Beauty ratings dataset "
          "contains no survey responses, interview transcripts or review text, and this study does not "
          "invent any. This appendix gives the instruments and analysis protocol needed to collect that "
          "evidence in a live deployment. Section 6 (Step 5) uses the behavioural signals that do exist.",
          italic=False)

    rep.h("A.1 In-app recommendation survey (5-point Likert, shown after a recommendation carousel)", 2)
    items = pd.DataFrame([
        ("Q1", "Relevance", "The recommended products match my interests."),
        ("Q2", "Novelty", "The recommendations showed me products I did not know about."),
        ("Q3", "Diversity", "The recommendations were varied rather than repetitive."),
        ("Q4", "Transparency", "I understand why these products were recommended to me."),
        ("Q5", "Trust", "I trust the recommendations on this site."),
        ("Q6", "Control", "I can easily tell the site what I do not want to see."),
        ("Q7", "Intention", "I am likely to buy one of the recommended products."),
        ("Q8", "Open text", "What, if anything, would make these recommendations more useful to you?"),
    ], columns=["Item", "Construct", "Statement (1 = strongly disagree ... 5 = strongly agree)"])
    rep.table(items, "In-app survey items. Q1-Q7 Likert; Q8 open-ended (input to thematic and sentiment analysis).",
              col_widths=[0.5, 1.1, 4.9], font_size=9)
    rep.bullets([
        ("Sampling: ", "random 2% of sessions that render a recommendation module, stratified by A/B arm and persona; "
                       "maximum one invitation per user per 30 days."),
        ("Sample size: ", "to detect a 0.15-point difference in mean Likert score (SD of about 1.0) between arms with "
                          "alpha = 0.05 and power = 0.8, about 700 completed responses per arm are required."),
        ("Analysis: ", "designate Q1 relevance as primary and treat the other ordinal items as a Holm-adjusted "
                       "secondary family. Use ordinal regression or Mann-Whitney U for arm differences. Assess "
                       "scale reliability only after establishing construct validity; Q4, Q5 and Q6 measure "
                       "different constructs and are not assumed to form a trust scale. Check non-response "
                       "against behavioural covariates."),
    ])

    rep.h("A.2 Post-purchase questionnaire (sent 14 days after delivery)", 2)
    rep.numbered([
        "Did a recommendation on the site lead you to this product? (Yes / No / Not sure)",
        "How satisfied are you with the product? (1-5)",
        "How well did the product match what the recommendation led you to expect? (1-5)",
        "Would you like to see more products like this one? (thumbs up / thumbs down)",
        "Open text: tell us about anything that surprised or disappointed you.",
    ])

    rep.h("A.3 Semi-structured interview guide (target n = 24, 45 minutes each)", 2)
    rep.p("Target 24 interviews, initially allocating participants across the observed behavioural segments and "
          "the two proposed online arms. Reserve at least six places for low-activity users outside the current "
          "training core. Adjust recruitment to improve the range and depth of accounts within the assignment's "
          "20-30 interview range. Segment labels are provisional; do not treat them as validated personas.")
    if personas:
        rep.bullets([f"Persona {p['persona']}: {p['persona_name']} ({p['share']:.0%} of evaluated users)" for p in personas])
    rep.numbered([
        "Warm-up: How do you usually discover new beauty products?",
        "Walk me through the last time you bought something after seeing a recommendation.",
        "Show the participant's own recommendation list (think-aloud): which would you click, which would you ignore, and why?",
        "When was a recommendation clearly wrong for you? How did that affect your trust in the site?",
        "Show the explanation panel ('Recommended because ...'). Does it help? What would you want it to say?",
        "Do the recommendations feel repetitive or narrow? Would you want more variety?",
        "How should the site behave when you buy a gift or try a new category (context shifts)?",
        "Wrap-up: one change that would make recommendations more useful.",
    ])

    rep.h("A.4 Thematic-analysis protocol and starting topics", 2)
    rep.p("Use reflexive thematic analysis: familiarisation, coding, theme development, review, definition, and "
          "write-up (Braun & Clarke, n.d.). Researchers keep analytic memos and discuss alternative interpretations. "
          "Inter-coder kappa thresholds and a fixed saturation stopping rule are not quality criteria for this "
          "approach. The topics below are sensitising prompts from the quantitative analysis, not discovered "
          "themes or a fixed coding frame. Develop themes from participant accounts and examine disconfirming cases.")
    codebook = pd.DataFrame([
        ("Relevance", "Recommendation fits needs/skin type/brand preferences", "Popularity-bias, cold-start metrics"),
        ("Repetition / filter bubble", "Too similar to past purchases; already owned", "History-similarity metric"),
        ("Discovery", "Found something new and useful", "Novelty, long-tail share"),
        ("Trust & transparency", "Understands/believes the reason shown", "SHAP/LIME explanation text"),
        ("Bad experience", "Recommended product disappointed (low rating)", "Negative-exposure / 1-star rate"),
        ("Context mismatch", "Gift purchases, seasonal needs, life changes", "Temporal drift"),
        ("Control", "Wants to hide items or tune preferences", "Explicit feedback (thumbs)"),
    ], columns=["Starting topic", "Possible meaning to explore", "Related quantitative signal"])
    rep.table(codebook, "Sensitising topics for future interviews; no themes have yet been identified.",
              col_widths=[1.4, 2.9, 2.2], font_size=9)

    rep.h("A.5 Sentiment-analysis plan for open-ended responses", 2)
    rep.bullets([
        "Pre-process: language detection, PII redaction (names, emails, order numbers) before storage.",
        "Model: a pre-trained transformer sentiment classifier validated on 300 manually labelled responses "
        "(macro-F1 reported); a lexicon baseline (VADER) is reported for comparison.",
        "Output: sentiment distribution per A/B arm and persona, and sentiment within each theme (aspect-level).",
        "Triangulation: correlate response sentiment with the respondent's own later star ratings and thumbs feedback.",
    ])

    rep.h("A.6 Ethics and consent", 2)
    rep.bullets([
        "Informed consent with an opt-out; interviews recorded only with explicit permission.",
        "Data minimisation: survey responses stored separately from purchase history and joined only by pseudonymous ID.",
        "Compensation and recruitment that do not depend on the participant's opinions.",
    ])
