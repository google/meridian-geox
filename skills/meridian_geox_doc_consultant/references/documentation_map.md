# Meridian GeoX Documentation Map

This document maps Meridian GeoX concepts and topics to their corresponding
pages on `https://developers.google.com/meridian/geox/`. Use this map to find
the relevant page to consult when answering user questions. To read a page,
fetch its Markdown version by appending `.md` to the URL listed below.

Freshness: summaries checked against the GeoX docs on 2026-10-09
(`meridian-geox` 1.0.1) and updated for weekly ingestion
(`meridian-geox` > 1.0.1); `.md` availability, the placeholder page, and the
notebook page checked on 2026-12-12; the agent skills page added on 2026-12-10.

The code names in each entry are the classes, functions, and parameters that the
page documents. Use them as keywords for direct term search.

## Documentation Map

*   **General Introduction & Setup:**

    *   `https://developers.google.com/meridian/geox/intro-to-geox` (What GeoX
        is, its core benefits, and an overview of the design, implement,
        analyze, and calibrate journey. Answers questions like "What is GeoX?"
        and "What's the workflow?")
    *   `https://developers.google.com/meridian/geox/install-geox`
        (Prerequisites, installing `meridian-geox` from PyPI, and installing it
        alongside Meridian with `google-meridian[meridian-geox]`. Answers
        questions like "How do I install it?" and which Python version to use.)
    *   `https://developers.google.com/meridian/geox/agent-skills` (The six
        GeoX agent skills and what each one writes, how the stages hand off
        through the `geox_project/` folder, installing them with
        `npx skills add google/meridian-geox` or by copying the `skills/`
        folders, their requirements (`meridian-geox`, or `google-meridian` for
        calibration), and the checkpoints where they stop for the user, such as
        the design lock and change control. Answers questions like "What skills
        are available?" and "How do I install the skills?")
    *   `https://developers.google.com/meridian/geox/glossary` (Definitions of
        key terms: alpha, CpIC, cooldown, geo groups, iCPD, MDE, power, pretest,
        and test. Use it for any term definition.)
    *   `https://developers.google.com/meridian/geox/faqs` (General concepts,
        differences from legacy GeoX, data, design and constraints (e.g.,
        `excluded_geos`, `included_control_geos`, `min_r2`, and
        `compare_designs`), implementation, and post-test analysis. Answers
        broad "Can I...?" and "Should I...?" questions.)
    *   `https://developers.google.com/meridian/geox/notebook` (Colab notebook
        examples: getting started with a single-cell or a multi-cell
        experiment, and calibrating a Meridian model with GeoX results. Answers
        questions like "Is there an example notebook?")

*   **Experiment Types:**

    *   `https://developers.google.com/meridian/geox/types-of-experiments`
        (Single-cell vs. multi-cell studies and the intervention types HOLDBACK,
        GO_DARK, and HEAVY_UP. Answers questions like "Holdback or go-dark?" and
        "Can I test two channels?")

*   **Data Preparation & Validation:**

    *   `https://developers.google.com/meridian/geox/prepare-your-pretest-data`
        (The daily (default) or native weekly data format
        (`time_granularity=TimeGranularity.WEEKLY`, `meridian-geox` > 1.0.1)
        with `date` (same-weekday week-start for weekly), `location`, and
        `conversions` columns, plus `spend` or one spend column per cell
        (`spend_cell_1`, `spend_cell_2`, ...); spend requirements per
        experiment type; the minimum pretest length (3N periods: days or
        weeks, with whole-week `experiment_duration` >= 2 weeks); and best
        practices: no metrics with negative values, don't disaggregate weekly
        rows, and one primary KPI (check secondary KPIs post-test with
        `analyze`). Answers questions like "What data do I need?" and
        questions about refunds, weekly data, and secondary KPIs.)
    *   `https://developers.google.com/meridian/geox/data-validation-and-quality-checks`
        (Validation checks, which raise a `ValueError`, vs. quality checks,
        which log warnings and return a `QualityCheckResult`, at both the design
        and analysis stages, including `DesignConfig.time_granularity`
        (`TimeGranularity.DAILY` or `TimeGranularity.WEEKLY`, inherited at
        analysis), whole-period `experiment_duration`, and the allowed values of
        `max_conversions_percent` and `cost_per_incremental_conversion`;
        automatic geo and date exclusions controlled by `QualityCheckConfig`
        (`exclude_geos_no_response`, `exclude_outlier_dates`). Answers questions
        like "Why were geos or dates excluded?", "What values are allowed?", and
        "What does this warning mean?")

*   **Experiment Design:**

    *   `https://developers.google.com/meridian/geox/intro-to-design` (What a
        design is: a geo assignment blueprint plus power metrics. Answers
        questions like "What does the design step produce?")
    *   `https://developers.google.com/meridian/geox/design-methodology`
        (Stratified vs. random sampling, the design search pipeline, and the
        evaluation metrics: R-squared, the A/A p-value, and the MDE. Its search
        settings (`n_candidates`, `n_ranked_candidates`, `num_strata`, `min_r2`)
        are documented on the `api-reference` page. Answers questions like "How
        are candidates ranked?" and "Why stratified sampling?")
    *   `https://developers.google.com/meridian/geox/config-your-preferred-design`
        (Walkthrough of `run_design` with `DesignConfig` (e.g.,
        `experiment_duration`, `time_granularity` with `TimeGranularity.DAILY`
        or `TimeGranularity.WEEKLY`, `experiment_types`,
        `cost_per_incremental_conversion`), `Constraints` (e.g.,
        `excluded_geos`, `excluded_dates`, `budget_constraint`,
        `max_conversions_percent`), and `Budget`; evaluating viability,
        R-squared adjustment (`min_r2`), A/A troubleshooting, plotting
        (`plot_design`), export (`export_to_json`), and multi-cell designs.
        Answers questions like "How do I set a budget or exclusions?" and "What
        if the A/A test failed?")
    *   `https://developers.google.com/meridian/geox/compare-methodologies`
        (Comparing TBR under different assignment rules
        (`GeoAssignmentRule.RANDOM` vs. `GeoAssignmentRule.STRATIFIED_SAMPLING`)
        with `compare_designs`. Answers questions like "Random or stratified
        sampling?")
    *   `https://developers.google.com/meridian/geox/troubleshooting` (MDE deep
        dive; budget vs. MDE vs. design-implied CpIC (`design_implied_cpic`);
        what to do when no design fits (raise the budget in `Constraints`, then
        increase `experiment_duration` or `max_conversions_percent`); and
        seasonal peaks, such as heavy-up, go-dim, and placebo checks on past
        peaks. Answers questions like "Why is my MDE so high?", "Is my test
        powered?", and "Can I test during Black Friday?")

*   **Implementation:**

    *   `https://developers.google.com/meridian/geox/implementation-of-geo-testing`
        (The timeline (7-14 weeks), KPI and geo-unit choice, positive and
        presence targeting, targeting per experiment type, isolation, and
        multi-cell targeting. Answers questions like "How do I launch?", "Which
        targeting settings do I use?", and "Can I swap a geo?")

*   **Analysis & Inference:**

    *   `https://developers.google.com/meridian/geox/intro-to-analysis`
        (Overview of the analysis: preparing data, counterfactual modeling,
        robust inference, outputs, and calibration. Answers questions like "How
        does the analysis work?")
    *   `https://developers.google.com/meridian/geox/prepare-your-analysis-data`
        (Loading the saved design (`Design.load_from_json`), setting
        `AnalysisConfig` (`design`, `analysis_start_date`, `analysis_end_date`),
        preparing daily or weekly data that covers both the pretest and test
        periods, and running `analyze`, which inherits `time_granularity`
        (`TimeGranularity`) from the design (week-start dates for weekly).
        Answers questions like "How do I run the analysis?" and questions about
        the analysis window, including a cooldown period (extend
        `analysis_end_date`).)
    *   `https://developers.google.com/meridian/geox/counterfactual-modeling`
        (The average treatment effect on the treated (ATT) and the
        business-as-usual counterfactual framing. Answers questions like "What
        is the counterfactual?")
    *   `https://developers.google.com/meridian/geox/time-based-regression` (TBR
        math: aggregation, pretest fit, counterfactual, incremental conversions,
        and the adjustment per experiment type. Answers questions like "How is
        lift computed?")
    *   `https://developers.google.com/meridian/geox/robust-inference`
        (Design-aware placebo inference: the assignment mechanism, placebo
        vectors, the empirical null distribution, and p-values and CIs. Its
        settings (`n_placebo_candidates`, `n_top_placebos`, `min_placebo_r2`,
        `min_placebo_count_warning`, `min_placebo_count_error`) are documented
        on the `api-reference` page. Answers questions like "Where do the
        p-values come from?" and questions about placebo warnings.)
    *   `https://developers.google.com/meridian/geox/analysis-outputs` (The
        `AnalysisResult` and its per-cell `AnalysisMetrics`: `lift`,
        `percent_lift`, and `icpd`, each with `point_estimate`, `lower_bound`,
        `upper_bound`, and `p_value`; plus the four-chart `plot_analysis` suite.
        Answers questions like "What does iCPD mean?" and "How do I read the
        charts?")

*   **API Reference:**

    *   `https://developers.google.com/meridian/geox/api-reference` (Every
        public class and function, with fields and defaults: `DesignConfig`
        (including `time_granularity`), `TimeGranularity` (`DAILY`, `WEEKLY`),
        `Constraints`, `Budget`, `DesignSet`, `Design`, `PerCellDesign`,
        `QualityCheckConfig`, `AnalysisConfig`, `AnalysisResult`, and
        `AnalysisMetrics`, including advanced settings such as `n_candidates`,
        `n_ranked_candidates`, `num_strata`, `pretest_end_date`, `test_type`,
        and the placebo settings. Use it for exact parameter names and default
        values.)

*   **Placeholder Pages:**

    *   `https://developers.google.com/meridian/geox/operational-modes`
        (Unlisted placeholder page with no content as of the freshness date.
        Don't fetch it.)

*   **Meridian MMM Pages Used for Calibration:**

    *   `https://developers.google.com/meridian/docs/advanced-modeling/set-custom-priors-past-experiments`
        (`CalibrationBuilder`: registering GeoX experiments (from a GeoX
        `AnalysisResult`) or generic experiments, spend, recency, and duration
        adjustments, and merging experiments.)
    *   `https://developers.google.com/meridian/docs/advanced-modeling/roi-priors-and-calibration`
        (Why to calibrate, and relevance considerations, including the estimand
        mismatch for marginal-lift tests.)
    *   `https://developers.google.com/meridian/docs/user-guide/agent-skills`
        (The Meridian MMM agent skills, such as model building.)
    *   For any other Meridian MMM question, use the `meridian-doc-consultant`
        skill.

TREAT THE ABOVE MAPPING AS A GUIDE, NOT AN EXHAUSTIVE LIST.
