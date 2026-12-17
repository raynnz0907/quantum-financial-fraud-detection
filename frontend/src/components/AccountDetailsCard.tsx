import React from "react";
import { ArrowUpRight, Landmark, ShieldAlert, X } from "lucide-react";
import type { AccountDetailResponse, GraphNode } from "../types/api";
import { GlassCard, RiskBadge, formatUSD } from "./BrandLogo";

interface AccountDetailsCardProps {
  detail: AccountDetailResponse | null;
  fallbackNode?: GraphNode | null;
  loading?: boolean;
  onClose?: () => void;
  actionLabel?: string;
  onAction?: (accountId: string) => void;
}

export const AccountDetailsCard: React.FC<AccountDetailsCardProps> = ({
  detail,
  fallbackNode,
  loading = false,
  onClose,
  actionLabel,
  onAction,
}) => {
  if (!detail && !fallbackNode && !loading) return null;

  const accountId = detail?.account_id || fallbackNode?.id || "";
  const accountType = detail?.account_type || fallbackNode?.role || "BANK_ACCOUNT";
  const riskCategory = detail?.risk_profile.risk_category || fallbackNode?.risk_category || "LOW";
  const riskScore = detail?.risk_profile.risk_score ?? fallbackNode?.risk_score ?? 0;

  return (
    <GlassCard className="space-y-4 border-slate-200">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3 min-w-0">
          <div className="p-2.5 rounded-xl bg-[#0A4F55]/10 text-[#0A4F55] shrink-0">
            <Landmark className="w-5 h-5" />
          </div>
          <div className="min-w-0">
            <p className="text-[11px] uppercase tracking-wider text-[#0A4F55] font-semibold">
              {accountType} · Complete Account Profile
            </p>
            <h3 className="text-base sm:text-lg font-bold text-[#0F292E] break-all">
              {accountId}
            </h3>
            {detail && (
              <p className="text-[11px] text-[#0F292E]/60 mt-0.5">
                First seen:{" "}
                {detail.first_seen_at ? new Date(detail.first_seen_at).toLocaleString() : "—"} ·
                Last seen:{" "}
                {detail.last_seen_at ? new Date(detail.last_seen_at).toLocaleString() : "—"}
              </p>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <RiskBadge category={riskCategory} score={riskScore} />
          {actionLabel && onAction && accountId && (
            <button
              type="button"
              onClick={() => onAction(accountId)}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#0A4F55] text-white text-xs font-medium hover:bg-[#07393E] transition"
            >
              {actionLabel} <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          )}
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded-lg hover:bg-slate-100 text-[#0F292E]/60"
              aria-label="Close account details"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      {loading && !detail ? (
        <p className="text-xs text-[#0F292E]/60 py-4">Loading complete account records...</p>
      ) : (
        detail && (
          <>
            {/* Financial & Activity Totals */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="p-3 rounded-xl bg-slate-50/90 border border-slate-200/70">
                <p className="text-[#0F292E]/55">Total Sent</p>
                <p className="font-semibold tabular-nums mt-0.5 text-[#0F292E]">
                  {formatUSD(detail.total_sent)}
                </p>
                <p className="text-[10px] text-[#0F292E]/55">{detail.tx_count_out} outgoing tx</p>
              </div>
              <div className="p-3 rounded-xl bg-slate-50/90 border border-slate-200/70">
                <p className="text-[#0F292E]/55">Total Received</p>
                <p className="font-semibold tabular-nums mt-0.5 text-[#0F292E]">
                  {formatUSD(detail.total_received)}
                </p>
                <p className="text-[10px] text-[#0F292E]/55">{detail.tx_count_in} incoming tx</p>
              </div>
              <div className="p-3 rounded-xl bg-slate-50/90 border border-slate-200/70">
                <p className="text-[#0F292E]/55">Average Amount</p>
                <p className="font-semibold tabular-nums mt-0.5 text-[#0F292E]">
                  {formatUSD(detail.avg_tx_amount)}
                </p>
                <p className="text-[10px] text-[#0F292E]/55">
                  {detail.connected_accounts.length} counterparties
                </p>
              </div>
              <div className="p-3 rounded-xl bg-slate-50/90 border border-slate-200/70">
                <p className="text-[#0F292E]/55">Alerts / Status</p>
                <p className="font-semibold tabular-nums mt-0.5 text-[#0F292E]">
                  {detail.risk_profile.alert_count} alert(s)
                </p>
                <p className="text-[10px] text-[#0F292E]/55">
                  {detail.is_synthetic ? "Synthetic/Simulated Data" : "Production Data"}
                </p>
              </div>
            </div>

            {/* 4-Layer Risk Signal Breakdown */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              {[
                { label: "Classical ML", val: detail.risk_profile.classical_score },
                { label: "Quantum VQC", val: detail.risk_profile.quantum_score },
                { label: "Behavioural Anomaly", val: detail.risk_profile.anomaly_score },
                { label: "Graph Structure", val: detail.risk_profile.graph_score },
              ].map((sig) => (
                <div key={sig.label} className="p-2.5 rounded-xl bg-slate-50/90 border border-slate-200/70">
                  <div className="flex justify-between">
                    <span className="text-[#0F292E]/65">{sig.label}</span>
                    <span className="font-semibold tabular-nums">{sig.val.toFixed(1)}</span>
                  </div>
                  <div className="mt-1.5 h-1.5 rounded-full bg-slate-200 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-[#0A4F55]"
                      style={{ width: `${Math.min(100, sig.val)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>

            {/* Risk Factors & Graph Indicators */}
            {(detail.risk_profile.factors.length > 0 ||
              (fallbackNode?.reasons && fallbackNode.reasons.length > 0)) && (
              <div className="space-y-1.5">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-[#0F292E]/55">
                  Risk &amp; Structural Indicators
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {Array.from(
                    new Set([
                      ...detail.risk_profile.factors,
                      ...(fallbackNode?.reasons || []),
                    ])
                  ).map((factor, idx) => (
                    <span
                      key={idx}
                      className="px-2.5 py-1 rounded-lg bg-amber-500/10 text-amber-900 border border-amber-500/20 text-[11px]"
                    >
                      {factor}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {/* Connected Counterparties + Recent Transfers + Alerts */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 text-xs">
              <div className="space-y-1.5">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-[#0F292E]/55">
                  Connected Counterparties ({detail.connected_accounts.length})
                </p>
                <div className="space-y-1.5 max-h-44 overflow-y-auto pr-1">
                  {detail.connected_accounts.slice(0, 15).map((cp) => (
                    <div
                      key={cp.account_id}
                      className="flex items-center justify-between p-2 rounded-lg bg-slate-50/90 border border-slate-200/70"
                    >
                      <div className="min-w-0">
                        <p className="font-medium text-[#0F292E] truncate">{cp.account_id}</p>
                        <p className="text-[10px] text-[#0F292E]/55">
                          {cp.direction} · {cp.tx_count} tx
                        </p>
                      </div>
                      <span className="tabular-nums font-semibold shrink-0 ml-2">
                        {formatUSD(cp.total_amount)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-[#0F292E]/55">
                  Recent Transfers ({detail.outgoing_transactions.length + detail.incoming_transactions.length})
                </p>
                <div className="space-y-1.5 max-h-44 overflow-y-auto pr-1">
                  {[
                    ...detail.outgoing_transactions.map((t) => ({ ...t, dir: "OUT" as const })),
                    ...detail.incoming_transactions.map((t) => ({ ...t, dir: "IN" as const })),
                  ]
                    .sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime())
                    .slice(0, 15)
                    .map((tx) => (
                      <div
                        key={`${tx.dir}_${tx.transaction_id}`}
                        className="flex items-center justify-between p-2 rounded-lg bg-slate-50/90 border border-slate-200/70"
                      >
                        <div className="min-w-0">
                          <p className="font-medium text-[#0F292E] truncate">
                            {tx.dir === "OUT" ? `→ ${tx.receiver_account_id}` : `← ${tx.sender_account_id}`}
                          </p>
                          <p className="text-[10px] text-[#0F292E]/55">{tx.transaction_type}</p>
                        </div>
                        <span className="tabular-nums font-semibold shrink-0 ml-2">
                          {formatUSD(tx.amount)}
                        </span>
                      </div>
                    ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-[#0F292E]/55">
                  Account Alerts ({detail.alerts.length})
                </p>
                <div className="space-y-1.5 max-h-44 overflow-y-auto pr-1">
                  {detail.alerts.length === 0 ? (
                    <p className="text-[#0F292E]/50 p-2">No alerts generated for this account.</p>
                  ) : (
                    detail.alerts.slice(0, 10).map((al) => (
                      <div
                        key={al.id}
                        className="p-2 rounded-lg bg-red-500/5 border border-red-500/15 space-y-1"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="inline-flex items-center gap-1 font-mono text-[10px] font-semibold text-red-700 truncate">
                            <ShieldAlert className="w-3 h-3 shrink-0" />
                            {al.transaction_id}
                          </span>
                          <span className="tabular-nums font-bold text-red-700">
                            {al.risk_score.toFixed(1)}
                          </span>
                        </div>
                        <p className="text-[10px] text-[#0F292E]/70 truncate">
                          {al.reasons[0] || al.severity} ({al.status})
                        </p>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </div>
          </>
        )
      )}
    </GlassCard>
  );
};
