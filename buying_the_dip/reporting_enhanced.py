"""Enhanced HTML reporting with implementability and consistency analyses."""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from buying_the_dip.models import ComparisonResult, IndexAnalysisResult, SimulationOutput
from buying_the_dip.reporting import (
    HtmlReportBuilder as BaseHtmlReportBuilder,
    _format_large_number,
    _format_percent_axis_decimal,
)


class HtmlReportBuilder(BaseHtmlReportBuilder):
    """Extended report builder with implementability and consistency views."""

    def _build_main_page(
        self,
        results: list[IndexAnalysisResult],
        page_names: dict[str, str],
        generated_at: str,
    ) -> str:
        """Render the main hub page with extra cross-index analyses."""

        overview_cards = self._build_overview_cards(results)
        overview_chart_html = ""
        if self.config.report.include_overview_chart:
            overview_chart = self._plot_overview_indices(results)
            overview_chart_html = (
                '<div class="figure-grid">'
                + self._figure_card(
                    "Normalized price path by index",
                    overview_chart,
                    wide=True,
                )
                + "</div>"
            )

        index_reports_table = self._frame_to_html(
            self._build_index_reports_table(results, page_names),
            escape=False,
        )
        comparison_table = self._frame_to_html(
            self._build_main_comparison_table(results),
            escape=False,
            classes=["table", "comparison-table"],
        )
        implementability_table = self._frame_to_html(
            self._build_main_implementability_table(results),
            escape=False,
            classes=["table", "comparison-table"],
        )
        consistency_table = self._frame_to_html(
            self._build_main_consistency_table(results),
            escape=False,
            classes=["table", "comparison-table"],
        )
        methodology_html = self._build_methodology_section()

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{html.escape(self._project_title())}</title>
    <style>
        {self._build_css()}
    </style>
</head>
<body>
    <div class="container">
        <section class="panel hero">
            <h1>{html.escape(self._project_title())}</h1>
            <p class="muted">Generated at {generated_at}.</p>
            <div class="metrics-grid">{overview_cards}</div>
        </section>

        <section class="panel">
            <div class="section-title-row">
                <h2>Index reports</h2>
            </div>
            <p class="muted">
                Quick navigation table with one link per index and a minimal index summary.
            </p>
            {index_reports_table}
        </section>

        <section class="panel">
            <div class="section-title-row">
                <h2>General comparison</h2>
            </div>
            <p class="muted">
                Side-by-side annualized-return comparison for DCA, peak-based BtD, and fixed-window BtD.
                The final row aggregates only alpha values across indices so the two BtD variants
                can be compared directly at the portfolio-selection level.
            </p>
            {overview_chart_html}
            {comparison_table}
        </section>

        <section class="panel">
            <div class="section-title-row">
                <h2>Hindsight low vs 5% trigger</h2>
            </div>
            <p class="muted">
                Full-sample comparison of the hindsight-low reference and the configured
                drawdown-trigger rule within each BtD family. The gap is trigger-rule return
                minus hindsight-low return.
            </p>
            {implementability_table}
        </section>

        <section class="panel">
            <div class="section-title-row">
                <h2>Consistency of advantage</h2>
            </div>
            <p class="muted">
                Simulation-based robustness summary for fixed-window BtD versus DCA. The hindsight-low and 5% trigger win rates are the
                share of simulation windows with positive annual alpha, and the alpha-distribution
                columns report p10 / median / p90.
            </p>
            {consistency_table}
        </section>

        <section class="panel">
            <div class="section-title-row">
                <h2>Methodology</h2>
            </div>
            {methodology_html}
        </section>
    </div>
    {self._build_modal_markup()}
    <script>
        {self._build_javascript()}
    </script>
</body>
</html>
"""

    def _build_index_page(
        self,
        result: IndexAnalysisResult,
        generated_at: str,
        home_file_name: str,
    ) -> str:
        """Render one standalone HTML page for a single index."""

        data_start = result.input_data["date"].iloc[0].strftime("%Y-%m-%d")
        data_end = result.input_data["date"].iloc[-1].strftime("%Y-%m-%d")
        cards = self._build_metric_cards(result)
        strategy_table = self._frame_to_html(self._build_strategy_summary(result))
        comparison_table = self._frame_to_html(self._build_comparison_summary(result))
        implementability_table = self._frame_to_html(
            self._build_theoretical_vs_implementable_summary(result)
        )
        figure_html = self._build_strategy_figures(result)
        simulation_html = self._build_simulation_section(result)
        symbol_html = html.escape(result.symbol) if result.symbol else "N/A"

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{html.escape(result.index_name)} - {html.escape(self._project_title())}</title>
    <style>
        {self._build_css()}
    </style>
</head>
<body>
    <div class="container">
        <section class="panel hero">
            <a class="button-link" href="{html.escape(home_file_name)}">&larr; Back to main report</a>
            <h1>{html.escape(result.index_name)}</h1>
            <p class="muted">Generated at {generated_at}.</p>
            <p class="muted">
                Data source: {html.escape(self._display_source_label(result.source_label))}<br>
                Symbol: {symbol_html}<br>
                Date range: {data_start} to {data_end}
            </p>
            <div class="metrics-grid">{cards}</div>
        </section>

        <section class="panel">
            <div class="section-title-row">
                <h2>Strategy comparison</h2>
            </div>
            <p class="muted">
                Comparison of DCA with Peak-based BtD and Fixed-window BtD, each using a hindsight-low or drawdown-trigger rule.
            </p>
            {strategy_table}
        </section>

        <section class="panel">
            <div class="section-title-row">
                <h2>BtD alpha versus DCA</h2>
            </div>
            <p class="muted">
                Alpha is reported for both hindsight-low and drawdown-trigger BtD variants relative to DCA.
            </p>
            {comparison_table}
        </section>

        <section class="panel">
            <div class="section-title-row">
                <h2>Hindsight low vs 5% trigger</h2>
            </div>
            <p class="muted">
                Comparison of hindsight-low and drawdown-trigger results for the same index.
            </p>
            {implementability_table}
        </section>

        <section class="panel">
            <div class="section-title-row">
                <h2>Main charts</h2>
            </div>
            <p class="muted">Click any chart to expand it.</p>
            <div class="figure-grid">{figure_html}</div>
        </section>

        {simulation_html}

        <section class="panel footer-panel">
            <a class="button-link" href="{html.escape(home_file_name)}">&larr; Back to main report</a>
        </section>
    </div>
    {self._build_modal_markup()}
    <script>
        {self._build_javascript()}
    </script>
</body>
</html>
"""

    def _build_methodology_section(self) -> str:
        """Render the simulation design, strategy rules, and result comparison."""

        dca_period = self.config.strategies.dca.period
        dca_anchor = self.config.strategies.dca.anchor
        periodic_window = self.config.strategies.btd_periodic.period_days
        peak_threshold = self.config.strategies.btd_original.implementable_drawdown_threshold_pct
        window_threshold = self.config.strategies.btd_periodic.implementable_drawdown_threshold_pct
        simulation_intervals = ", ".join(
            str(value) for value in self.config.simulation.contribution_intervals_days
        )
        simulation_horizons = ", ".join(
            str(value) for value in self.config.simulation.horizons_years
        )
        simulation_start_windows = self.config.simulation.window_count
        return f"""
<div class="methodology-grid">
    <article class="method-card">
        <h3>1. Simulation design</h3>
        <p>
            The robustness sweep varies contribution intervals of <strong>{html.escape(simulation_intervals)} days</strong>
            and investment horizons of <strong>{html.escape(simulation_horizons)} years</strong>.
            For each interval and horizon, it evaluates up to <strong>{simulation_start_windows}</strong>
            start windows across each index's available history.
        </p>
        <p>
            A period is the spacing between contributions. A horizon is the length of one
            simulated investment window.
        </p>
    </article>

    <article class="method-card">
        <h3>2. Data preparation</h3>
        <p>
            Each index uses its available daily closing-price history. Dates are parsed and
            sorted, duplicate dates are removed, and missing or non-positive prices are excluded.
            Each analysis uses the available start and end dates for that index.
        </p>
    </article>

    <article class="method-card">
        <h3>3. DCA baseline and contributions</h3>
        <p>
            DCA contributes every <strong>{html.escape(str(dca_period))}</strong> at
            <strong>{html.escape(str(dca_anchor))}</strong>. Its linear cash mode accrues
            capital between contribution dates; uninvested cash stays idle until the next
            scheduled investment and does not earn the index return.
        </p>
    </article>

    <article class="method-card">
        <h3>4. Peak-based BtD: Hindsight low</h3>
        <p>
            The price history is divided into cycles between successive all-time highs.
            After each cycle is complete, the rule selects its lowest daily close and allocates
            the available capital there. The cycle low is only known afterward, so this is a
            hindsight reference.
        </p>
    </article>

    <article class="method-card">
        <h3>5. Peak-based BtD: {peak_threshold * 100:g}% trigger</h3>
        <p>
            The rule tracks the latest all-time high and buys on the first subsequent close
            that is at least <strong>{peak_threshold * 100:g}%</strong> below that high.
            It uses only information available on the decision date and does not wait for the
            later cycle low.
        </p>
    </article>

    <article class="method-card">
        <h3>6. Fixed-window BtD: Hindsight low</h3>
        <p>
            Time is divided into fixed windows of <strong>{periodic_window} days</strong> in the
            main backtest. Once a window ends, the rule selects its lowest daily close and
            allocates the contribution there. This is also a hindsight reference.
        </p>
    </article>

    <article class="method-card">
        <h3>7. Fixed-window BtD: {window_threshold * 100:g}% trigger</h3>
        <p>
            Within each fixed window, the rule tracks the running high and buys at the first
            close that is at least <strong>{window_threshold * 100:g}%</strong> below it. If the
            threshold is not reached, it buys at the window end. Cash is available on scheduled
            contribution dates rather than accruing continuously.
        </p>
    </article>

    <article class="method-card">
        <h3>8. Comparing results</h3>
        <p>
            Visible wealth includes invested holdings and any idle cash. Total return compares
            final visible wealth with capital made available; annualized return adjusts for the
            length of each period. Alpha is strategy return minus DCA return. The trigger-rule
            gap is trigger-rule return minus hindsight-low return.
        </p>
        <p>
            In the simulations, win rate is the share of windows with positive annual alpha.
            The p10 / median / p90 values show how results vary across those windows.
        </p>
    </article>
</div>
"""

    def _build_metric_cards(self, result: IndexAnalysisResult) -> str:
        """Build the comparative card grid for one index page."""

        periodic_consistency = self._overall_consistency_metrics(
            result.simulation,
            "annual_alpha_implementable",
        )
        cards = [
            (
                "DCA annualized return",
                self._format_percent(
                    self._annualized_return(result.dca.final_return, result.input_data)
                ),
            ),
            (
                "Peak-based BtD (Hindsight low) alpha vs DCA",
                self._format_percent_or_na(
                    result.original_vs_dca.annual_alpha
                    if result.original_vs_dca is not None
                    else None
                ),
            ),
            (
                "Peak-based BtD (5% trigger) alpha vs DCA",
                self._format_percent_or_na(
                    result.original_implementable_vs_dca.annual_alpha
                    if result.original_implementable_vs_dca is not None
                    else None
                ),
            ),
            (
                "Fixed-window BtD (Hindsight low) alpha vs DCA",
                self._format_percent_or_na(
                    result.periodic_vs_dca.annual_alpha
                    if result.periodic_vs_dca is not None
                    else None
                ),
            ),
            (
                "Fixed-window BtD (5% trigger) alpha vs DCA",
                self._format_percent_or_na(
                    result.periodic_implementable_vs_dca.annual_alpha
                    if result.periodic_implementable_vs_dca is not None
                    else None
                ),
            ),
            (
                "Fixed-window 5% trigger win rate",
                self._format_percent_or_na(periodic_consistency.get("win_rate")),
            ),
        ]
        return "".join(
            f'<div class="metric-card"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(value)}</div></div>'
            for label, value in cards
        )

    def _build_strategy_summary(self, result: IndexAnalysisResult) -> pd.DataFrame:
        """Return the comparative strategy table for one index."""

        rows = [self._strategy_summary_row(result.dca, result.input_data)]
        for output in (
            result.btd_original,
            result.btd_original_implementable,
            result.btd_periodic,
            result.btd_periodic_implementable,
        ):
            if output is not None:
                rows.append(self._strategy_summary_row(output, result.input_data))
        return pd.DataFrame(rows)

    def _build_comparison_summary(self, result: IndexAnalysisResult) -> pd.DataFrame:
        """Return the BtD-versus-DCA alpha table for one index."""

        rows: list[dict[str, str]] = []
        for comparison in (
            result.original_vs_dca,
            result.original_implementable_vs_dca,
            result.periodic_vs_dca,
            result.periodic_implementable_vs_dca,
        ):
            if comparison is not None:
                rows.append(self._comparison_summary_row(comparison))
        if not rows:
            rows.append({"Comparison": "No comparison enabled."})
        return pd.DataFrame(rows)

    def _build_main_implementability_table(
        self,
        results: list[IndexAnalysisResult],
    ) -> pd.DataFrame:
        """Build the cross-index implementability table."""

        rows: list[dict[str, str]] = []
        for result in results:
            rows.append(
                {
                    "Index": result.index_name,
                    "Peak-based hindsight annualized return": self._format_percent_or_na(
                        self._strategy_annualized_return(result, "original")
                    ),
                    "Peak-based BtD (5% trigger) annualized return": self._format_percent_or_na(
                        self._strategy_annualized_return(result, "original_implementable")
                    ),
                    "Peak-based trigger-rule gap": self._format_percent_or_na(
                        self._annualized_gap(
                            result,
                            result.btd_original_implementable,
                            result.btd_original,
                        )
                    ),
                    "Fixed-window hindsight annualized return": self._format_percent_or_na(
                        self._strategy_annualized_return(result, "periodic")
                    ),
                    "Fixed-window BtD (5% trigger) annualized return": self._format_percent_or_na(
                        self._strategy_annualized_return(result, "periodic_implementable")
                    ),
                    "Fixed-window trigger-rule gap": self._format_percent_or_na(
                        self._annualized_gap(
                            result,
                            result.btd_periodic_implementable,
                            result.btd_periodic,
                        )
                    ),
                }
            )
        return pd.DataFrame(rows)

    def _build_main_consistency_table(
        self,
        results: list[IndexAnalysisResult],
    ) -> pd.DataFrame:
        """Build the cross-index simulation-consistency table."""

        rows: list[dict[str, str]] = []
        for result in results:
            theoretical = self._overall_consistency_metrics(
                result.simulation,
                "annual_alpha_theoretical",
            )
            implementable = self._overall_consistency_metrics(
                result.simulation,
                "annual_alpha_implementable",
            )
            rows.append(
                {
                    "Index": result.index_name,
                    "Simulation windows": self._format_count(theoretical.get("count")),
                    "Hindsight low win rate": self._format_percent_or_na(
                        theoretical.get("win_rate")
                    ),
                    "Hindsight low alpha distribution": self._format_distribution_text(
                        theoretical
                    ),
                    "5% trigger win rate": self._format_percent_or_na(
                        implementable.get("win_rate")
                    ),
                    "5% trigger alpha distribution": self._format_distribution_text(
                        implementable
                    ),
                }
            )
        return pd.DataFrame(rows)

    def _build_theoretical_vs_implementable_summary(
        self,
        result: IndexAnalysisResult,
    ) -> pd.DataFrame:
        """Return the per-index implementation-gap summary table."""

        rows: list[dict[str, str]] = []
        rows.append(
            self._implementation_gap_row(
                variant_label="Peak-based BtD",
                result=result,
                theoretical_output=result.btd_original,
                implementable_output=result.btd_original_implementable,
                theoretical_vs_dca=result.original_vs_dca,
                implementable_vs_dca=result.original_implementable_vs_dca,
            )
        )
        rows.append(
            self._implementation_gap_row(
                variant_label="Fixed-window BtD",
                result=result,
                theoretical_output=result.btd_periodic,
                implementable_output=result.btd_periodic_implementable,
                theoretical_vs_dca=result.periodic_vs_dca,
                implementable_vs_dca=result.periodic_implementable_vs_dca,
            )
        )
        return pd.DataFrame(rows)

    def _implementation_gap_row(
        self,
        variant_label: str,
        result: IndexAnalysisResult,
        theoretical_output,
        implementable_output,
        theoretical_vs_dca: ComparisonResult | None,
        implementable_vs_dca: ComparisonResult | None,
    ) -> dict[str, str]:
        """Build one theoretical-versus-implementable summary row."""

        theoretical_return = (
            self._annualized_return(theoretical_output.final_return, result.input_data)
            if theoretical_output is not None
            else None
        )
        implementable_return = (
            self._annualized_return(implementable_output.final_return, result.input_data)
            if implementable_output is not None
            else None
        )
        return {
            "Variant": variant_label,
            "Hindsight low annualized return": self._format_percent_or_na(
                theoretical_return
            ),
            "5% trigger annualized return": self._format_percent_or_na(
                implementable_return
            ),
            "Trigger-rule gap": self._format_percent_or_na(
                self._difference(implementable_return, theoretical_return)
            ),
            "Hindsight low alpha vs DCA": self._format_percent_or_na(
                theoretical_vs_dca.annual_alpha if theoretical_vs_dca else None
            ),
            "5% trigger alpha vs DCA": self._format_percent_or_na(
                implementable_vs_dca.annual_alpha if implementable_vs_dca else None
            ),
            "Alpha gap": self._format_percent_or_na(
                self._difference(
                    implementable_vs_dca.annual_alpha
                    if implementable_vs_dca is not None
                    else None,
                    theoretical_vs_dca.annual_alpha
                    if theoretical_vs_dca is not None
                    else None,
                )
            ),
            "Hindsight low contributions": self._format_count(
                theoretical_output.contribution_count if theoretical_output else None
            ),
            "5% trigger contributions": self._format_count(
                implementable_output.contribution_count if implementable_output else None
            ),
        }

    def _build_simulation_section(self, result: IndexAnalysisResult) -> str:
        """Build the optional simulation section for one index page."""

        if (
            not self.config.report.include_simulation
            or result.simulation is None
            or result.simulation.aggregated_results.empty
        ):
            return ""

        summary_table = self._frame_to_html(self._build_simulation_table(result))
        consistency_table = self._frame_to_html(
            self._build_simulation_consistency_table(result)
        )
        figures: list[str] = [
            self._figure_card(
                "Mean annual alpha by interval and horizon (hindsight low)",
                self._plot_simulation_metric_heatmap(
                    result.simulation,
                    "annual_alpha_theoretical_mean",
                    "Mean annual alpha (hindsight low)",
                ),
                wide=True,
            ),
            self._figure_card(
                "Mean annual alpha as the horizon increases",
                self._plot_simulation_metric_lines(
                    result.simulation,
                    "annual_alpha_theoretical_mean",
                    "Mean annual alpha by horizon (hindsight low)",
                ),
                wide=True,
            ),
            self._figure_card(
                "Win rate by interval and horizon (hindsight low)",
                self._plot_simulation_metric_heatmap(
                    result.simulation,
                    "theoretical_win_rate",
                    "Win rate (hindsight low)",
                ),
                wide=True,
            ),
        ]

        if result.btd_periodic_implementable is not None:
            figures.extend(
                [
                    self._figure_card(
                        "Mean annual alpha by interval and horizon (5% trigger)",
                        self._plot_simulation_metric_heatmap(
                            result.simulation,
                            "annual_alpha_implementable_mean",
                            "Mean annual alpha (5% trigger)",
                        ),
                        wide=True,
                    ),
                    self._figure_card(
                        "Mean annual alpha as the horizon increases (5% trigger)",
                        self._plot_simulation_metric_lines(
                            result.simulation,
                            "annual_alpha_implementable_mean",
                            "Mean annual alpha by horizon (5% trigger)",
                        ),
                        wide=True,
                    ),
                    self._figure_card(
                        "Win rate by interval and horizon (5% trigger)",
                        self._plot_simulation_metric_heatmap(
                            result.simulation,
                            "implementable_win_rate",
                            "Win rate (5% trigger)",
                        ),
                        wide=True,
                    ),
                ]
            )

        figures_html = "\n".join(figures)
        return f"""
<section class="panel">
    <div class="section-title-row">
        <h2>Simulation</h2>
    </div>
    <p class="muted">
        Periodic DCA and both Fixed-window BtD rules are simulated over
        the configured horizons and intervals. The summary table shows the strongest combinations,
        while the consistency table aggregates win rate and alpha distribution by investment period.
    </p>
    <div class="figure-grid">{figures_html}</div>
    <h3>Top simulation combinations</h3>
    {summary_table}
    <h3>Consistency of advantage by investment period</h3>
    {consistency_table}
</section>
"""

    def _build_simulation_table(self, result: IndexAnalysisResult) -> pd.DataFrame:
        """Return the top simulation combinations for one index."""

        simulation_frame = result.simulation.aggregated_results.copy()
        sort_column = "annual_alpha_theoretical_mean"
        if (
            "annual_alpha_implementable_mean" in simulation_frame.columns
            and simulation_frame["annual_alpha_implementable_mean"].notna().any()
        ):
            sort_column = "annual_alpha_implementable_mean"
        simulation_frame = simulation_frame.sort_values(
            by=sort_column,
            ascending=False,
        ).head(self.config.report.max_simulation_rows)

        rows: list[dict[str, str]] = []
        for _, row in simulation_frame.iterrows():
            rows.append(
                {
                    "Horizon (years)": f"{int(row['horizon_years'])}",
                    "Investment period (days)": f"{int(row['contribution_interval_days'])}",
                    "Windows": self._format_count(row.get("window_count")),
                    "Hindsight-low mean alpha": self._format_percent_or_na(
                        row.get("annual_alpha_theoretical_mean")
                    ),
                    "Hindsight low win rate": self._format_percent_or_na(
                        row.get("theoretical_win_rate")
                    ),
                    "5% trigger mean alpha": self._format_percent_or_na(
                        row.get("annual_alpha_implementable_mean")
                    ),
                    "5% trigger win rate": self._format_percent_or_na(
                        row.get("implementable_win_rate")
                    ),
                    "Trigger-rule alpha gap": self._format_percent_or_na(
                        row.get("implementable_minus_theoretical_annual_alpha_mean")
                    ),
                }
            )
        return pd.DataFrame(rows)

    def _build_simulation_consistency_table(
        self,
        result: IndexAnalysisResult,
    ) -> pd.DataFrame:
        """Return a compact simulation-consistency summary by interval."""

        raw_results = result.simulation.raw_results
        rows: list[dict[str, str]] = []
        for interval_days, frame in raw_results.groupby(
            "contribution_interval_days",
            sort=True,
        ):
            theoretical = self._alpha_series_metrics(frame["annual_alpha_theoretical"])
            implementable = self._alpha_series_metrics(frame["annual_alpha_implementable"])
            rows.append(
                {
                    "Investment period (days)": f"{int(interval_days)}",
                    "Simulation windows": self._format_count(theoretical.get("count")),
                    "Hindsight low win rate": self._format_percent_or_na(
                        theoretical.get("win_rate")
                    ),
                    "Hindsight low alpha distribution": self._format_distribution_text(
                        theoretical
                    ),
                    "5% trigger win rate": self._format_percent_or_na(
                        implementable.get("win_rate")
                    ),
                    "5% trigger alpha distribution": self._format_distribution_text(
                        implementable
                    ),
                }
            )
        return pd.DataFrame(rows)

    def _plot_simulation_metric_heatmap(
        self,
        simulation: SimulationOutput,
        value_column: str,
        title: str,
    ) -> str:
        """Plot a simulation metric heatmap."""

        source_frame = simulation.aggregated_results
        if value_column.endswith("win_rate"):
            source_frame = simulation.consistency_results

        pivot = source_frame.pivot(
            index="contribution_interval_days",
            columns="horizon_years",
            values=value_column,
        ).sort_index(axis=0).sort_index(axis=1)

        figure, axis = self._create_figure(figsize=(10, 5.2))
        image = axis.imshow(pivot.to_numpy(), aspect="auto", origin="lower")
        axis.set_title(title)
        axis.set_xlabel("Investment horizon (years)")
        axis.set_ylabel("Investment period (days)")
        axis.set_xticks(np.arange(len(pivot.columns)))
        axis.set_xticklabels(pivot.columns.astype(int))
        axis.set_yticks(np.arange(len(pivot.index)))
        axis.set_yticklabels(pivot.index.astype(int))
        self._apply_axis_style(axis)

        color_bar = figure.colorbar(image, ax=axis)
        color_bar.ax.yaxis.set_major_formatter(
            FuncFormatter(_format_percent_axis_decimal)
        )
        color_bar.ax.tick_params(colors=self.muted_text_color)
        color_bar.ax.yaxis.label.set_color(self.text_color)
        color_bar.outline.set_edgecolor(self.border_color)

        for row_index in range(pivot.shape[0]):
            for column_index in range(pivot.shape[1]):
                value = pivot.iloc[row_index, column_index]
                axis.text(
                    column_index,
                    row_index,
                    self._format_percent_or_na(value),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=self.text_color,
                )

        figure.tight_layout()
        return self._figure_to_base64(figure)

    def _plot_simulation_metric_lines(
        self,
        simulation: SimulationOutput,
        value_column: str,
        title: str,
    ) -> str:
        """Plot a simulation metric across horizons for each investment period."""

        source_frame = simulation.aggregated_results
        if value_column.endswith("win_rate"):
            source_frame = simulation.consistency_results

        figure, axis = self._create_figure(figsize=(12, 4.6))
        for interval_days, frame in source_frame.groupby(
            "contribution_interval_days",
            sort=True,
        ):
            ordered = frame.sort_values("horizon_years")
            axis.plot(
                ordered["horizon_years"],
                ordered[value_column],
                label=f"{int(interval_days)}",
            )

        horizon_values = source_frame["horizon_years"].dropna().astype(int)
        if not horizon_values.empty:
            min_horizon = int(horizon_values.min())
            max_horizon = int(horizon_values.max())
            axis.set_xlim(min_horizon, max_horizon)
            axis.set_xticks(np.arange(min_horizon, max_horizon + 1, 1))

        axis.set_title(title)
        axis.set_xlabel("Investment horizon (years)")
        axis.set_ylabel("Mean annual alpha")
        axis.yaxis.set_major_formatter(FuncFormatter(_format_percent_axis_decimal))
        self._apply_axis_style(axis)
        self._style_legend(axis, ncols=2, title="Investment period (days)")
        figure.tight_layout()
        return self._figure_to_base64(figure)

    def _strategy_annualized_return(
        self,
        result: IndexAnalysisResult,
        strategy_kind: str,
    ) -> float | None:
        """Return the annualized return for one optional strategy."""

        strategy = None
        if strategy_kind == "original":
            strategy = result.btd_original
        elif strategy_kind == "original_implementable":
            strategy = result.btd_original_implementable
        elif strategy_kind == "periodic":
            strategy = result.btd_periodic
        elif strategy_kind == "periodic_implementable":
            strategy = result.btd_periodic_implementable

        if strategy is None:
            return None
        return self._annualized_return(strategy.final_return, result.input_data)

    @staticmethod
    def _difference(value_a: float | None, value_b: float | None) -> float | None:
        """Return a simple difference if both values are present."""

        if value_a is None or value_b is None:
            return None
        if pd.isna(value_a) or pd.isna(value_b):
            return None
        return float(value_a) - float(value_b)

    def _annualized_gap(
        self,
        result: IndexAnalysisResult,
        output_a,
        output_b,
    ) -> float | None:
        """Return the gap in annualized return between two strategy outputs."""

        if output_a is None or output_b is None:
            return None
        return self._difference(
            self._annualized_return(output_a.final_return, result.input_data),
            self._annualized_return(output_b.final_return, result.input_data),
        )

    def _overall_consistency_metrics(
        self,
        simulation: SimulationOutput | None,
        alpha_column: str,
    ) -> dict[str, float | int | None]:
        """Aggregate consistency metrics across every simulation window."""

        if simulation is None or simulation.raw_results.empty or alpha_column not in simulation.raw_results:
            return {}
        return self._alpha_series_metrics(simulation.raw_results[alpha_column])

    @staticmethod
    def _alpha_series_metrics(series: pd.Series) -> dict[str, float | int | None]:
        """Return win-rate and percentile metrics for one alpha series."""

        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            return {}
        return {
            "count": int(numeric.size),
            "win_rate": float((numeric > 0).mean()),
            "p10": float(numeric.quantile(0.10)),
            "median": float(numeric.median()),
            "p90": float(numeric.quantile(0.90)),
        }

    def _format_distribution_text(self, metrics: dict[str, float | int | None]) -> str:
        """Format p10 / median / p90 into a compact text cell."""

        if not metrics:
            return "N/A"
        return " / ".join(
            [
                self._format_percent_or_na(metrics.get("p10")),
                self._format_percent_or_na(metrics.get("median")),
                self._format_percent_or_na(metrics.get("p90")),
            ]
        )

    @staticmethod
    def _format_count(value: object) -> str:
        """Format an integer count or return N/A."""

        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "N/A"
        return f"{int(value):,}"
