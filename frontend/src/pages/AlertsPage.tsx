import React, { useEffect, useState } from "react";
import { CheckCircle2, ShieldAlert } from "lucide-react";
import { GlassCard, RiskBadge, formatUSD } from "../components/BrandLogo";
import { api } from "../services/api";
import type { FraudAlertItem } from "../types/api";

interface AlertsPageProps {
  onInvestigateAccount: (accountId: string) => void;
  onAlertsChanged: () => void;
}

const STATUS_OPTIONS: Array<FraudAlertItem["status"]> = [
  "New",
  "Under Investigation",
  "Reviewed",
  "Resolved",
];

export const AlertsPage: React.FC<AlertsPageProps> = ({
  onInvestigateAccount,
  onAlertsChanged,
}) => {
  const [alerts, setAlerts] = useState<FraudAlertItem[]>([]);
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [severityFilter, setSeverityFilter] = useState("ALL");
  const [notesDraft, setNotesDraft] = useState<Record<number, string>>({});
  const [savingId, setSavingId] = useState<number | null>(null);

  const loadAlerts = async () => {
    const res = await api.getAlerts({
      status: statusFilter,
      severity: severityFilter,
      limit: 150,
    });
    setAlerts(res.items);
  };

  useEffect(() => {
    loadAlerts();
  }, [statusFilter, severityFilter]);

  const handleUpdate = async (alert: FraudAlertItem, nextStatus: FraudAlertItem["status"]) => {
    setSavingId(alert.id);
    try {
      const updated = await api.updateAlert(alert.id, {
        status: nextStatus,
        analyst_notes: notesDraft[alert.id] ?? alert.analyst_notes ?? undefined,
      });
      setAlerts((prev) => prev.map((a) => (a.id === updated.id ? updated : a)));
      onAlertsChanged();
    } finally {
      setSavingId(null);
    }
  };

  return (
    <div className="space-y-5">
      <GlassCard className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs text-[#0F292E]/70">
          <ShieldAlert className="w-4 h-4 text-[#0A4F55]" />
          <span>
            Alerts require human AML investigation and never automatically block customer accounts.
          </span>
        </div>
        <div className="flex items-center gap-2.5 text-xs">
          <select
            value={severityFilter}
            onChange={(e) => setSeverityFilter(e.target.value)}
            className="px-3 py-1.5 rounded-xl bg-white/80 border border-[#0A4F55]/15"
          >
            <option value="ALL">All Severities</option>
            <option value="HIGH">High Severity</option>
            <option value="MEDIUM">Medium Severity</option>
          </select>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="px-3 py-1.5 rounded-xl bg-white/80 border border-[#0A4F55]/15"
          >
            <option value="ALL">All Statuses</option>
            {STATUS_OPTIONS.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </div>
      </GlassCard>

      {alerts.length === 0 ? (
        <GlassCard className="py-12 text-center text-sm text-[#0F292E]/55">
          No fraud alerts match the selected filters. Run Risk Detection on the Overview page to generate alerts.
        </GlassCard>
      ) : (
        <div className="space-y-3">
          {alerts.map((alert) => (
            <GlassCard key={alert.id} className="space-y-3">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2.5 flex-wrap">
                    <span className="font-mono text-xs font-bold text-[#0A4F55]">
                      {alert.transaction_id}
                    </span>
                    <RiskBadge category={alert.severity} score={alert.risk_score} />
                    <span className="px-2 py-0.5 rounded-md bg-[#0A4F55]/8 text-[#0A4F55] text-[11px] font-medium">
                      {alert.transaction_type}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs text-[#0F292E]/80">
                    <button
                      type="button"
                      onClick={() => onInvestigateAccount(alert.sender_account_id)}
                      className="font-semibold hover:text-[#0A4F55] hover:underline"
                    >
                      {alert.sender_account_id}
                    </button>
                    <span className="mx-1.5">→</span>
                    <button
                      type="button"
                      onClick={() => onInvestigateAccount(alert.receiver_account_id)}
                      className="font-semibold hover:text-[#0A4F55] hover:underline"
                    >
                      {alert.receiver_account_id}
                    </button>
                    <span className="mx-2 text-[#0F292E]/35">|</span>
                    <strong className="tabular-nums">{formatUSD(alert.amount)}</strong>
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <select
                    disabled={savingId === alert.id}
                    value={alert.status}
                    onChange={(e) => handleUpdate(alert, e.target.value as FraudAlertItem["status"])}
                    className="px-3 py-1.5 rounded-xl bg-white border border-[#0A4F55]/20 text-xs font-medium text-[#0F292E]"
                  >
                    {STATUS_OPTIONS.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                  {alert.status !== "Resolved" && (
                    <button
                      type="button"
                      disabled={savingId === alert.id}
                      onClick={() => handleUpdate(alert, "Resolved")}
                      className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-700 disabled:opacity-50"
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" /> Resolve
                    </button>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {alert.reasons.map((reason, idx) => (
                  <span
                    key={idx}
                    className="px-2.5 py-1 rounded-lg bg-slate-50/85 border border-[#0A4F55]/10 text-[11px] text-[#0F292E]/80"
                  >
                    {reason}
                  </span>
                ))}
              </div>

              {alert.transaction_path.length > 2 && (
                <p className="text-[11px] font-mono text-[#0F292E]/65">
                  Path: {alert.transaction_path.join(" → ")}
                </p>
              )}

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <input
                  type="text"
                  value={notesDraft[alert.id] ?? alert.analyst_notes ?? ""}
                  onChange={(e) =>
                    setNotesDraft((prev) => ({ ...prev, [alert.id]: e.target.value }))
                  }
                  placeholder="Add analyst investigation note..."
                  className="flex-1 min-w-[220px] px-3 py-1.5 rounded-xl bg-white/80 border border-[#0A4F55]/12 text-xs"
                />
                <button
                  type="button"
                  disabled={savingId === alert.id}
                  onClick={() => handleUpdate(alert, alert.status)}
                  className="px-3 py-1.5 rounded-xl border border-[#0A4F55]/20 bg-white text-xs font-medium text-[#0A4F55] hover:bg-[#0A4F55]/8"
                >
                  Save Note
                </button>
              </div>
            </GlassCard>
          ))}
        </div>
      )}
    </div>
  );
};
