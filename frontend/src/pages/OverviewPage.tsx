import React from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Database,
  Play,
  ShieldAlert,
  Users,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { EmptyDataBanner, GlassCard, RiskBadge, StatCard, formatUSD } from "../components/BrandLogo";
import type {
  DatasetSummaryResponse,
  DetectionSummaryResponse,
  FraudAlertItem,
  RawFileItem,
} from "../types/api";

interface OverviewPageProps {
  datasetSummary: DatasetSummaryResponse | null;
  detectionSummary: DetectionSummaryResponse | null;
  recentAlerts: FraudAlertItem[];
  rawFiles: RawFileItem[];
  busyAction: string | null;
  onQuickLoadRaw: (filename: string) => void;
  onRunDetection: () => void;
  onNavigate: (tab: string, context?: { accountId?: string; txId?: string }) => void;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({
  datasetSummary,
  detectionSummary,
  recentAlerts,
  rawFiles,
  busyAction,
  onQuickLoadRaw,
  onRunDetection,
  onNavigate,
}) => {
  const totalTx = detectionSummary?.total_transactions ?? datasetSummary?.total_transactions ?? 0;
  const totalAccounts = detectionSummary?.total_accounts ?? datasetSummary?.total_accounts ?? 0;
  const suspiciousTx = detectionSummary?.suspicious_transactions ?? 0;
  const highRiskAccounts = detectionSummary?.high_risk_accounts ?? 0;
  const totalVolume = detectionSummary?.total_volume ?? datasetSummary?.total_volume ?? 0;
  const detectionRate = detectionSummary?.detection_rate_pct ?? 0;

  const typeData = Object.entries(datasetSummary?.transaction_type_breakdown || {}).map(
    ([type, count]) => ({ type, count })
  );

  if (totalTx === 0) {
    return (
      <div className="space-y-6">
        <EmptyDataBanner
          title="No Transactions Loaded Yet"
          description="Ingest a stratified slice from your raw PaySim or IBM AML datasets in data/raw/, or upload a CSV in Settings & Configuration."
          actionLabel={
            rawFiles.length > 0 ? `Load 1,500 Rows from ${rawFiles[0].filename}` : undefined
          }
          onAction={rawFiles.length > 0 ? () => onQuickLoadRaw(rawFiles[0].filename) : undefined}
          busy={busyAction === "load-raw"}
        />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Top Action Strip */}
      <div className="glass-panel-subtle px-5 py-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3 text-sm text-[#0F292E]/75">
          <Database className="w-4 h-4 text-[#0A4F55]" />
          <span>
            Active volume: <strong className="text-[#0F292E] tabular-nums">{formatUSD(totalVolume)}</strong>
          </span>
          <span className="text-[#0A4F55]/30">•</span>
          <span>
            Flagged rate: <strong className="text-[#0F292E] tabular-nums">{detectionRate}%</strong>
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={onRunDetection}
            className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-xl bg-[#0A4F55] text-white text-xs font-medium hover:bg-[#07393E] disabled:opacity-50 transition"
          >
            <Play className="w-3.5 h-3.5" />
            {busyAction === "run-detection" ? "Scoring..." : "Run Risk Detection"}
          </button>
        </div>
      </div>

      {/* Primary KPI Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          label="Total Transactions"
          value={totalTx.toLocaleString()}
          sublabel={`${datasetSummary?.total_datasets ?? 0} dataset(s) ingested`}
          icon={<Activity className="w-5 h-5" />}
        />
        <StatCard
          label="Monitored Accounts"
          value={totalAccounts.toLocaleString()}
          sublabel={`Avg volume ${formatUSD(totalAccounts ? totalVolume / totalAccounts : 0)}`}
          icon={<Users className="w-5 h-5" />}
        />
        <StatCard
          label="Suspicious Transactions"
          value={suspiciousTx.toLocaleString()}
          sublabel={`${detectionSummary?.high_alerts ?? 0} high · ${detectionSummary?.medium_alerts ?? 0} medium`}
          tone={suspiciousTx > 0 ? "warn" : "good"}
          icon={<AlertTriangle className="w-5 h-5" />}
        />
        <StatCard
          label="High-Risk Accounts"
          value={highRiskAccounts.toLocaleString()}
          sublabel={`${detectionSummary?.open_alerts ?? 0} open investigation alerts`}
          tone={highRiskAccounts > 0 ? "danger" : "good"}
          icon={<ShieldAlert className="w-5 h-5" />}
        />
      </div>

      {/* Volume & Type Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <GlassCard className="lg:col-span-2">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-[#0F292E]">Transaction Volume &amp; Suspicious Activity</h3>
              <p className="text-xs text-[#0F292E]/55">Time-bucketed USD flow across ingested transactions</p>
            </div>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={detectionSummary?.volume_trends || []}>
                <defs>
                  <linearGradient id="finintelVol" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#0A4F55" stopOpacity={0.28} />
                    <stop offset="95%" stopColor="#0A4F55" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(10,79,85,0.08)" />
                <XAxis dataKey="period" tick={{ fontSize: 10, fill: "#4B6368" }} minTickGap={24} />
                <YAxis
                  tick={{ fontSize: 10, fill: "#4B6368" }}
                  tickFormatter={(v) => (v >= 1e6 ? `$${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `$${(v / 1e3).toFixed(0)}k` : `$${v}`)}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "rgba(255,255,255,0.92)",
                    borderRadius: 12,
                    border: "1px solid rgba(10,79,85,0.15)",
                    fontSize: 12,
                  }}
                  formatter={(val: number, name: string) =>
                    name === "total_volume" ? [formatUSD(val), "Volume"] : [val, "Suspicious Tx"]
                  }
                />
                <Area
                  type="monotone"
                  dataKey="total_volume"
                  stroke="#0A4F55"
                  strokeWidth={2}
                  fill="url(#finintelVol)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <div className="mb-4">
            <h3 className="text-sm font-semibold text-[#0F292E]">Transaction Types</h3>
            <p className="text-xs text-[#0F292E]/55">Distribution across payment channels</p>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={typeData} layout="vertical" margin={{ left: 8, right: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(10,79,85,0.08)" />
                <XAxis type="number" tick={{ fontSize: 10, fill: "#4B6368" }} />
                <YAxis dataKey="type" type="category" width={88} tick={{ fontSize: 10, fill: "#0F292E" }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "rgba(255,255,255,0.92)",
                    borderRadius: 12,
                    border: "1px solid rgba(10,79,85,0.15)",
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="count" fill="#5D878C" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Recent Fraud Alerts */}
      <GlassCard>
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-sm font-semibold text-[#0F292E]">Recent Fraud &amp; AML Alerts</h3>
            <p className="text-xs text-[#0F292E]/55">
              Generated by the unified Classical + Quantum + Anomaly + Graph risk engine
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate("alerts")}
            className="inline-flex items-center gap-1 text-xs font-medium text-[#0A4F55] hover:underline"
          >
            View all alerts <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {recentAlerts.length === 0 ? (
          <div className="py-8 text-center text-sm text-[#0F292E]/55">
            No alerts generated yet. Click <strong>Run Risk Detection</strong> to score transactions.
          </div>
        ) : (
          <>
            {/* Mobile Card Layout */}
            <div className="md:hidden space-y-2.5">
              {recentAlerts.slice(0, 6).map((alert) => (
                <div
                  key={alert.id}
                  className="p-3 rounded-xl bg-slate-50/85 border border-[#0A4F55]/10 space-y-2 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] font-semibold text-[#0A4F55] truncate">
                      {alert.transaction_id}
                    </span>
                    <RiskBadge category={alert.severity} score={alert.risk_score} />
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-[#0F292E]/80">
                      {alert.sender_account_id} → {alert.receiver_account_id}
                    </span>
                    <span className="tabular-nums font-semibold shrink-0">
                      {formatUSD(alert.amount)}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#0F292E]/65 line-clamp-2">
                    {alert.reasons[0] || "Multi-layer risk threshold exceeded"}
                  </p>
                </div>
              ))}
            </div>

            {/* Desktop Table Layout */}
            <div className="hidden md:block overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#0A4F55]/10 text-[#0F292E]/55">
                    <th className="py-2.5 pr-3 font-medium">Transaction</th>
                    <th className="py-2.5 px-3 font-medium">Flow</th>
                    <th className="py-2.5 px-3 font-medium">Amount</th>
                    <th className="py-2.5 px-3 font-medium">Risk</th>
                    <th className="py-2.5 px-3 font-medium">Primary Reason</th>
                    <th className="py-2.5 pl-3 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#0A4F55]/8">
                  {recentAlerts.slice(0, 6).map((alert) => (
                    <tr key={alert.id} className="hover:bg-[#0A4F55]/[0.03] transition">
                      <td className="py-2.5 pr-3 font-mono text-[11px] text-[#0A4F55]">
                        {alert.transaction_id}
                      </td>
                      <td className="py-2.5 px-3">
                        <button
                          type="button"
                          onClick={() => onNavigate("accounts", { accountId: alert.sender_account_id })}
                          className="font-medium text-[#0F292E] hover:text-[#0A4F55] hover:underline"
                        >
                          {alert.sender_account_id}
                        </button>
                        <span className="mx-1.5 text-[#0F292E]/40">→</span>
                        <button
                          type="button"
                          onClick={() => onNavigate("accounts", { accountId: alert.receiver_account_id })}
                          className="text-[#0F292E]/75 hover:text-[#0A4F55] hover:underline"
                        >
                          {alert.receiver_account_id}
                        </button>
                      </td>
                      <td className="py-2.5 px-3 tabular-nums font-medium">{formatUSD(alert.amount)}</td>
                      <td className="py-2.5 px-3">
                        <RiskBadge category={alert.severity} score={alert.risk_score} />
                      </td>
                      <td className="py-2.5 px-3 text-[#0F292E]/70 max-w-xs truncate">
                        {alert.reasons[0] || "Multi-layer risk threshold exceeded"}
                      </td>
                      <td className="py-2.5 pl-3">
                        <span className="px-2 py-0.5 rounded-md bg-[#0A4F55]/8 text-[#0A4F55] font-medium">
                          {alert.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </GlassCard>
    </div>
  );
};
