import React, { useState } from "react";
import { Download, FileText } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { GlassCard, StatCard, formatUSD } from "../components/BrandLogo";
import { api } from "../services/api";
import type {
  DetectionSummaryResponse,
  FraudAlertItem,
  ModelPerformanceResponse,
} from "../types/api";

interface ReportsPageProps {
  detectionSummary: DetectionSummaryResponse | null;
  alerts: FraudAlertItem[];
  performance: ModelPerformanceResponse | null;
}

export const ReportsPage: React.FC<ReportsPageProps> = ({
  detectionSummary,
  alerts,
  performance,
}) => {
  const [generatedReport, setGeneratedReport] = useState<string | null>(null);

  const riskDistData = [
    { category: "Low Risk", count: detectionSummary?.low_risk_accounts ?? 0, color: "#0E9F6E" },
    { category: "Medium Risk", count: detectionSummary?.medium_risk_accounts ?? 0, color: "#D97706" },
    { category: "High Risk", count: detectionSummary?.high_risk_accounts ?? 0, color: "#DC2626" },
  ];

  const handleGenerateBrief = () => {
    const lines: string[] = [
      "# FININTEL Fraud & AML Investigation Report",
      `Generated: ${new Date().toISOString()}`,
      "",
      "## Executive Summary",
      `- Total Transactions Analyzed: ${detectionSummary?.total_transactions ?? 0}`,
      `- Monitored Accounts: ${detectionSummary?.total_accounts ?? 0}`,
      `- Total Transfer Volume: ${formatUSD(detectionSummary?.total_volume ?? 0)}`,
      `- Suspicious Transactions Flagged: ${detectionSummary?.suspicious_transactions ?? 0} (${detectionSummary?.detection_rate_pct ?? 0}%)`,
      `- High-Risk Accounts: ${detectionSummary?.high_risk_accounts ?? 0}`,
      `- Open Investigation Alerts: ${detectionSummary?.open_alerts ?? 0}`,
      "",
      "## Top Flagged Alerts",
    ];

    alerts.slice(0, 10).forEach((a, idx) => {
      lines.push(
        `${idx + 1}. **${a.transaction_id}** | ${a.sender_account_id} → ${a.receiver_account_id} | ${formatUSD(a.amount)} | Score ${a.risk_score} (${a.severity}) | Status: ${a.status}`
      );
      if (a.reasons.length > 0) lines.push(`   - Reasons: ${a.reasons.join("; ")}`);
    });

    if (performance?.comparison_summary) {
      lines.push("", "## Model Benchmark Summary", `- ${performance.comparison_summary.summary_note}`);
    }

    setGeneratedReport(lines.join("\n"));
  };

  const handleDownloadMarkdown = () => {
    if (!generatedReport) return;
    const blob = new Blob([generatedReport], { type: "text/markdown;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "finintel_investigation_report.md";
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Export Actions */}
      <GlassCard className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-[#0F292E]">Fraud &amp; AML Analytics Reports</h3>
          <p className="text-xs text-[#0F292E]/55">
            Export live alert audit tables to CSV or generate an executive investigation brief.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <a
            href={api.getAlertsCsvUrl()}
            download="finintel_fraud_alerts_report.csv"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-[#0A4F55]/20 bg-white text-xs font-medium text-[#0A4F55] hover:bg-[#0A4F55]/8"
          >
            <Download className="w-3.5 h-3.5" /> Export Alerts CSV
          </a>
          <button
            type="button"
            onClick={handleGenerateBrief}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#0A4F55] text-white text-xs font-medium hover:bg-[#07393E]"
          >
            <FileText className="w-3.5 h-3.5" /> Generate Investigation Report
          </button>
        </div>
      </GlassCard>

      {/* Key Statistics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Detection Rate"
          value={`${detectionSummary?.detection_rate_pct ?? 0}%`}
          sublabel={`${detectionSummary?.suspicious_transactions ?? 0} suspicious`}
        />
        <StatCard
          label="Total Alerts"
          value={detectionSummary?.total_alerts ?? 0}
          sublabel={`${detectionSummary?.open_alerts ?? 0} awaiting review`}
          tone="warn"
        />
        <StatCard
          label="High Severity"
          value={detectionSummary?.high_alerts ?? 0}
          sublabel={`${detectionSummary?.medium_alerts ?? 0} medium severity`}
          tone="danger"
        />
        <StatCard
          label="Models Evaluated"
          value={performance?.models.length ?? 0}
          sublabel={`Quantum: ${performance?.quantum_status ?? "—"}`}
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GlassCard>
          <h3 className="text-sm font-semibold text-[#0F292E] mb-1">Suspicious Transaction Trends</h3>
          <p className="text-xs text-[#0F292E]/55 mb-4">Count of flagged/fraud transactions over time</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={detectionSummary?.volume_trends || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(10,79,85,0.08)" />
                <XAxis dataKey="period" tick={{ fontSize: 10, fill: "#4B6368" }} minTickGap={24} />
                <YAxis tick={{ fontSize: 10, fill: "#4B6368" }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "rgba(255,255,255,0.94)",
                    borderRadius: 12,
                    border: "1px solid rgba(10,79,85,0.15)",
                    fontSize: 12,
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="suspicious_count"
                  name="Suspicious Tx"
                  stroke="#DC2626"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h3 className="text-sm font-semibold text-[#0F292E] mb-1">Account Risk Distribution</h3>
          <p className="text-xs text-[#0F292E]/55 mb-4">Accounts grouped by Low / Medium / High risk tier</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={riskDistData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(10,79,85,0.08)" />
                <XAxis dataKey="category" tick={{ fontSize: 11, fill: "#0F292E" }} />
                <YAxis tick={{ fontSize: 10, fill: "#4B6368" }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "rgba(255,255,255,0.94)",
                    borderRadius: 12,
                    border: "1px solid rgba(10,79,85,0.15)",
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="count" radius={[8, 8, 0, 0]}>
                  {riskDistData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Generated Investigation Report Preview */}
      {generatedReport && (
        <GlassCard className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#0F292E]">Generated Investigation Brief</h3>
            <button
              type="button"
              onClick={handleDownloadMarkdown}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0A4F55]/10 text-[#0A4F55] text-xs font-medium hover:bg-[#0A4F55]/15"
            >
              <Download className="w-3.5 h-3.5" /> Download .md
            </button>
          </div>
          <pre className="p-4 rounded-xl bg-slate-50/85 border border-[#0A4F55]/10 text-xs font-mono whitespace-pre-wrap text-[#0F292E]/85 max-h-72 overflow-y-auto">
            {generatedReport}
          </pre>
        </GlassCard>
      )}
    </div>
  );
};
