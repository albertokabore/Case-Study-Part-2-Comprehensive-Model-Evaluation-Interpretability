"""Proposed fieldwork and data collection; none is counted as completed research."""

RESEARCH_OBJECTIVES = [
    'Compare rating prediction and top-K ranking on chronological holdouts, with uncertainty estimates and corrected model comparisons.',
    'Measure catalogue coverage, novelty, diversity, and exposure concentration, and inspect cases where interaction recovery conflicts with a later rating.',
    'Examine the fitted models with SHAP, LIME, permutation, ablation, attention, embeddings, and response curves, keeping score explanation separate from user understanding.',
    'Specify the live experiment and participant research needed to connect offline performance with shopping outcomes, satisfaction, and trust.'
]

DATA_COLLECTION_PLAN = (
    'To complete the collection requirement, join impression, click, order, return, and feedback events using '
    'pseudonymous user IDs, product ASINs, event times, and stable assignment IDs. Product categories, descriptions, '
    'availability, and prices need versions valid at each event time. Check join coverage, duplicate event IDs, '
    'missingness, currencies, and late events before analysis. Only metadata available before a prediction may '
    'enter its features. Behavioural profiles can be derived from earlier interactions; demographic attributes '
    'must come from an appropriate consented source. These joins have not been performed on the ratings-only file.'
)

BUSINESS_METRICS = [
    ('Recommendation CTR', 'Recommendation clicks / rendered recommendation impressions.',
     'Impression and click logs; uncertainty clustered by assigned user.'),
    ('14-day purchase conversion', 'Enrolled users with a completed site purchase within 14 days / all enrolled users.',
     'Proposed live primary outcome; assignment and order timestamps.'),
    ('Revenue per enrolled user', 'Sum of eligible order revenue / all enrolled users, including zero-spend users.',
     'Order values and a prespecified treatment of cancellations and returns.'),
    ('Revenue lift', 'Treatment mean minus control mean; relative lift divides this difference by a nonzero control mean.',
     'Confidence interval and incremental serving cost; no monetary estimate is available here.'),
]

LIVE_EXPERIMENT_PLAN = [
    'Proposed design: assign eligible users 1:1 to popularity or hybrid before observing outcomes. Keep assignment '
    'across sessions and stratify on earlier activity and rating tendency; users with no history form an explicit stratum.',
    'Primary hypothesis: equal 14-day purchase probabilities in the two arms, tested two-sided at alpha .05. '
    'Plan for 80% power using a genuine purchase baseline and a stakeholder-approved minimum useful difference. '
    'The existing Hit@10 sample-size table is illustrative and cannot size this purchase experiment.',
    'Enroll over at least four complete weekly cycles and give each user the same 14-day follow-up. Before launch, '
    'choose the enrollment horizon from the required sample and measured traffic; extend that planned horizon if '
    'traffic is insufficient, without using treatment p-values to decide when to stop. Wait for the last cohort '
    'and the prespecified revenue/return window before final analysis.',
    'Analyse users by original assignment, including non-returners. Use a stratification-adjusted estimate for '
    'conversion, with the requested chi-square comparison as a sensitivity check. Compare user-level revenue '
    'with Welch t-tests and user-bootstrap intervals. CTR needs user-clustered uncertainty because one user can '
    'generate several impressions. Apply Holm adjustment to a declared secondary family.',
    'Before enrollment, set business thresholds for negative feedback, returns, catalogue exposure, failed requests, '
    'and latency. Check delivery and missing events alongside assignment balance. Rollout requires a practically '
    'useful primary effect with its confidence interval and acceptable guardrails; a small p-value alone is insufficient.'
]

SURVEY_ITEMS = [
    ('Q1', 'Relevance', 'The recommended products match my interests.'),
    ('Q2', 'Discovery', 'The recommendations showed me products I had not considered.'),
    ('Q3', 'Variety', 'The recommended products offered a useful range of choices.'),
    ('Q4', 'Understanding', 'I understand why these products were recommended to me.'),
    ('Q5', 'Trust', 'I can rely on these recommendations when deciding what to explore.'),
    ('Q6', 'Control', 'I can easily tell the site which recommendations I do not want.'),
    ('Q7', 'Open response', 'What would make these recommendations more useful to you?'),
]

SURVEY_PROTOCOL = (
    'This is an unfielded instrument. Q1-Q6 use 1 = strongly disagree through 5 = strongly agree, with a '
    'separate not-applicable option; Q7 is free text. Invite a random subset of users after a recorded module '
    'impression, sample within each trial arm, and limit repeat invitations. Preserve invitation and response '
    'denominators to examine nonresponse. Report item distributions and missing answers. Treat relevance as '
    'the proposed primary survey item and adjust the remaining comparisons with Holm. Account for allocation '
    'strata in ordinal analyses. The questions cover different constructs and are not assumed to form one scale.'
)

POST_PURCHASE_QUESTIONS = [
    'Did a recommendation help you discover this product? (Yes / No / Not sure)',
    'How satisfied are you with the product? (1 = very dissatisfied to 5 = very satisfied)',
    'How closely did the product match what the recommendation led you to expect? (1 = not at all to 5 = very closely; not applicable allowed)',
    'Would you want more recommendations like this? (Thumbs up / thumbs down / not sure)',
    'What, if anything, surprised or disappointed you? (Open response)',
]

INTERVIEW_RECRUITMENT = (
    'Target 24 interviews of about 45 minutes, within the required 20-30 range. Recruit across the proposed '
    'trial arms and activity segments, reserving at least six places for people outside the current training '
    'core. Seek both helpful and disappointing experiences. These are recruitment targets, not participant '
    'counts. Obtain consent, record only with permission, redact personal details, and compensate independently '
    'of the opinions expressed.'
)

INTERVIEW_QUESTIONS = [
    'Describe a recent shopping goal and how you searched for a suitable product.',
    'Walk through a recommendation list aloud: what would you explore or ignore, and why?',
    'Recall a recommendation that helped and one that missed your needs. What happened next?',
    'Inspect an explanation. What does it tell you, and what would you still need to know?',
    'When do recommendations feel repetitive? How do gifts, changing interests, or unfamiliar categories affect what you need?',
    'Show how you would dismiss an item or give feedback. What response would you expect from the system?',
]

QUALITATIVE_ANALYSIS = (
    'For thematic analysis, read and annotate the transcripts, code relevant passages, develop candidate themes, '
    'review them against the accounts, define their meaning, and write up supported interpretations (Braun & '
    'Clarke, 2006). Keep analytic memos and examine accounts that challenge an emerging interpretation. Relevance, '
    'repetition, discovery, control, and explanation clarity are starting questions, not observed themes. For '
    'sentiment analysis, first redact and language-check open responses; create a human-labelled evaluation '
    'subset with positive, negative, neutral, and mixed labels. Compare a lexicon baseline and a text classifier '
    'against those labels using macro-F1 and a confusion matrix before reporting arm-level sentiment. If '
    'responses are too few for a credible held-out evaluation, report manual coding and that limitation. '
    'No transcripts, discovered themes, sentiment scores, or participant quotations exist for this study.'
)

JOURNEY_PLAN = [
    ('Discovery', 'Module impression and click; ask whether the list offered a useful starting point.',
     'Check relevance and repetition; no browsing evidence collected.'),
    ('Consideration', 'Product detail and explanation views; ask what helped compare options.',
     'Check explanation comprehension and missing information; unmeasured.'),
    ('Purchase', 'Cart, checkout, and order events; ask what influenced the choice.',
     'Measure purchase completion; recommendations have no observed causal effect here.'),
    ('Use and feedback', 'Delivery, return, survey, and thumbs events; ask what matched expectations.',
     'Distinguish product dissatisfaction from recommendation quality; unmeasured.'),
    ('Return visit', 'Later exposures and voluntary feedback; ask whether choices feel narrow.',
     'Track preference changes and repeated exposure; no longitudinal feedback loop observed.'),
]

PERSONA_AND_FEEDBACK_PLAN = (
    'Use interviews to test whether the observed activity clusters reflect distinct goals, constraints, or '
    'decision habits. Only then develop evidence-based personas; do not infer age, gender, or other protected '
    'attributes from reviewer IDs. Add thumbs controls to rendered recommendations and log the impression, '
    'item, arm, timestamp, and optional dismissal reason. Historical stars mapped to positive or negative '
    'feedback do not establish that a thumbs interface was used. Link consented feedback to journey events '
    'to compare qualitative accounts with ranking outcomes, including cases where they disagree.'
)


def qualitative_markdown():
    """Notebook version of the same unfielded protocol presented in report section 6."""
    survey = '\n'.join(f'- {item}: {question}' for item, _, question in SURVEY_ITEMS)
    purchase = '\n'.join(f'- {question}' for question in POST_PURCHASE_QUESTIONS)
    interview = '\n'.join(f'- {question}' for question in INTERVIEW_QUESTIONS)
    journey = '\n'.join(f'- **{stage}:** {events} {risk}' for stage, events, risk in JOURNEY_PLAN)
    return (
        '### Proposed participant research (not conducted)\n\n'
        '#### In-app survey\n\n' + SURVEY_PROTOCOL + '\n\n' + survey +
        '\n\n#### Post-purchase questionnaire\n\nInvite consenting customers 14 days after confirmed '
        'delivery; no orders or deliveries are available in this dataset.\n\n' + purchase +
        '\n\n#### Interviews\n\n' + INTERVIEW_RECRUITMENT + '\n\n' + interview +
        '\n\n#### Thematic and sentiment analysis\n\n' + QUALITATIVE_ANALYSIS +
        '\n\n#### Personas, thumbs feedback, and journey research\n\n' + PERSONA_AND_FEEDBACK_PLAN +
        '\n\n' + journey
    )
