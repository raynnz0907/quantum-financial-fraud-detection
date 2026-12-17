import React, { useEffect, useState } from "react";
import { Search } from "lucide-react";
import { AccountDetailsCard } from "../components/AccountDetailsCard";
import { GlassCard, RiskBadge, StatCard, formatUSD } from "../components/BrandLogo";
import { NetworkGraphCanvas } from "../components/NetworkGraphCanvas";
import { api } from "../services/api";
import type { AccountDetailResponse, AccountSummary, GraphOverviewResponse } from "../types/api";

interface AccountInvestigationPageProps {
  initialAccountId: string | null;
}

export const AccountInvestigationPage: React.FC<AccountInvestigationPageProps> = ({
  initialAccountId,
}) => {
  const [search, setSearch] = useState("");
  const [accounts, setAccounts] = useState<AccountSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(initialAccountId);
  const [detail, setDetail] = useState<AccountDetailResponse | null>(null);
  const [clickedNodeId, setClickedNodeId] = useState<string | null>(null);
  const [clickedDetail, setClickedDetail] = useState<AccountDetailResponse | null>(null);
  const [loadingClicked, setLoadingClicked] = useState(false);
  const [ego, setEgo] = useState<{
    nodes: GraphOverviewResponse["nodes"];
    edges: GraphOverviewResponse["edges"];
  }>({ nodes: [], edges: [] });

  const loadAccountList = async (query = "") => {
    const res = await api.getAccounts({ limit: 40, search: query });
    setAccounts(res.items);
    if (!selectedId && res.items.length > 0) {
      setSelectedId(res.items[0].account_id);
    }
  };

  useEffect(() => {
    loadAccountList();
  }, []);

  useEffect(() => {
    if (initialAccountId) setSelectedId(initialAccountId);
  }, [initialAccountId]);

  useEffect(() => {
    if (!selectedId) return;
    let active = true;
    Promise.all([api.getAccountDetail(selectedId), api.getAccountNetwork(selectedId, 2)]).then(
      ([d, net]) => {
        if (!active) return;
        setDetail(d);
        setClickedNodeId(d.account_id);
        setClickedDetail(d);
        setEgo({ nodes: net.nodes || [], edges: net.edges || [] });
      }
    );
    return () => {
      active = false;
    };
  }, [selectedId]);

  useEffect(() => {
    if (!clickedNodeId || clickedNodeId === detail?.account_id) {
      if (detail) setClickedDetail(detail);
      setLoadingClicked(false);
      return;
    }
    let active = true;
    setLoadingClicked(true);
    api
      .getAccountDetail(clickedNodeId)
      .then((d) => {
        if (active) setClickedDetail(d);
      })
      .finally(() => {
        if (active) setLoadingClicked(false);
      });
    return () => {
      active = false;
    };
  }, [clickedNodeId, detail]);

  return (
    <div className="grid grid-cols-1 xl:grid-cols-4 gap-5">
      {/* Account Directory Sidebar */}
      <GlassCard className="xl:col-span-1 space-y-3 h-fit">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            loadAccountList(search);
          }}
          className="relative"
        >
          <Search className="w-3.5 h-3.5 text-[#0F292E]/40 absolute left-3 top-2.5" />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search account ID..."
            className="w-full pl-8 pr-3 py-2 rounded-xl bg-white/80 border border-[#0A4F55]/15 text-xs focus:outline-none focus:border-[#0A4F55]"
          />
        </form>
        <div className="space-y-1.5 max-h-56 xl:max-h-[580px] overflow-y-auto pr-1">
          {accounts.map((acct) => (
            <button
              key={acct.account_id}
              type="button"
              onClick={() => setSelectedId(acct.account_id)}
              className={`w-full text-left p-2.5 rounded-xl border transition text-xs ${
                selectedId === acct.account_id
                  ? "bg-[#0A4F55] text-white border-[#0A4F55]"
                  : "bg-white/60 hover:bg-white border-[#0A4F55]/10 text-[#0F292E]"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold truncate">{acct.account_id}</span>
                <span className="tabular-nums text-[11px] opacity-85">{acct.risk_score.toFixed(0)}</span>
              </div>
              <p className={`text-[11px] mt-0.5 ${selectedId === acct.account_id ? "text-white/75" : "text-[#0F292E]/55"}`}>
                {acct.tx_count_out} out · {acct.tx_count_in} in · {formatUSD(acct.total_sent + acct.total_received)}
              </p>
            </button>
          ))}
        </div>
      </GlassCard>

      {/* Account Investigation Workbench */}
      <div className="xl:col-span-3 space-y-5">
        {!detail ? (
          <GlassCard className="py-16 text-center text-sm text-[#0F292E]/55">
            Select an account on the left to inspect its behavioural history, risk score, and counterparties.
          </GlassCard>
        ) : (
          <>
            <GlassCard className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <p className="text-[11px] uppercase tracking-wider text-[#0A4F55] font-semibold">
                  {detail.account_type} Account Profile
                </p>
                <h2 className="text-xl font-bold text-[#0F292E]">{detail.account_id}</h2>
                <p className="text-xs text-[#0F292E]/60 mt-0.5">
                  Active window:{" "}
                  {detail.first_seen_at ? new Date(detail.first_seen_at).toLocaleDateString() : "—"} to{" "}
                  {detail.last_seen_at ? new Date(detail.last_seen_at).toLocaleDateString() : "—"}
                </p>
              </div>
              <div className="flex items-center gap-3">
                <RiskBadge
                  category={detail.risk_profile.risk_category}
                  score={detail.risk_profile.risk_score}
                />
              </div>
            </GlassCard>

            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <StatCard label="Total Sent" value={formatUSD(detail.total_sent)} sublabel={`${detail.tx_count_out} outgoing`} />
              <StatCard label="Total Received" value={formatUSD(detail.total_received)} sublabel={`${detail.tx_count_in} incoming`} />
              <StatCard label="Average Tx" value={formatUSD(detail.avg_tx_amount)} sublabel={`${detail.connected_accounts.length} counterparties`} />
              <StatCard
                label="Alert Count"
                value={detail.risk_profile.alert_count}
                tone={detail.risk_profile.alert_count > 0 ? "danger" : "good"}
                sublabel={`Graph ${detail.risk_profile.graph_score.toFixed(0)} · Anom ${detail.risk_profile.anomaly_score.toFixed(0)}`}
              />
            </div>

            {/* 4-Signal Risk Breakdown & Factors */}
            <GlassCard className="space-y-3">
              <h3 className="text-sm font-semibold text-[#0F292E]">Multi-Layer Risk Signal Breakdown</h3>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                {[
                  { label: "Classical ML", val: detail.risk_profile.classical_score },
                  { label: "Quantum VQC", val: detail.risk_profile.quantum_score },
                  { label: "Behavioural Anomaly", val: detail.risk_profile.anomaly_score },
                  { label: "Graph Structure", val: detail.risk_profile.graph_score },
                ].map((sig) => (
                  <div key={sig.label} className="p-3 rounded-xl bg-slate-50/85">
                    <div className="flex justify-between">
                      <span className="text-[#0F292E]/65">{sig.label}</span>
                      <span className="font-semibold tabular-nums">{sig.val.toFixed(1)}</span>
                    </div>
                    <div className="mt-2 h-1.5 rounded-full bg-[#0A4F55]/10 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-[#0A4F55]"
                        style={{ width: `${Math.min(100, sig.val)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
              {detail.risk_profile.factors.length > 0 && (
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {detail.risk_profile.factors.map((f, i) => (
                    <span key={i} className="px-2.5 py-1 rounded-lg bg-amber-500/10 text-amber-900 text-[11px]">
                      {f}
                    </span>
                  ))}
                </div>
              )}
            </GlassCard>

            {/* Ego-network + Clicked Bank Account Details */}
            {ego.nodes.length > 0 && (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 px-1">
                  <h3 className="text-sm font-semibold text-[#0F292E]">
                    Account Relationship Ego-Network (2-Hop)
                  </h3>
                  <span className="text-xs text-[#0F292E]/60">
                    Click any account node to inspect all details (shorter edge = higher fraud score)
                  </span>
                </div>
                <NetworkGraphCanvas
                  nodes={ego.nodes}
                  edges={ego.edges}
                  focalNodeId={detail.account_id}
                  selectedNodeId={clickedNodeId || detail.account_id}
                  onSelectNode={(n) => setClickedNodeId(n.id)}
                />

                <AccountDetailsCard
                  detail={clickedDetail}
                  fallbackNode={ego.nodes.find((n) => n.id === clickedNodeId) || null}
                  loading={loadingClicked}
                  actionLabel={
                    clickedDetail && clickedDetail.account_id !== detail.account_id
                      ? "Focus Network Here"
                      : undefined
                  }
                  onAction={(acctId) => setSelectedId(acctId)}
                />
              </div>
            )}

            {/* Incoming & Outgoing Transfers + Connected Accounts */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <GlassCard>
                <h3 className="text-sm font-semibold text-[#0F292E] mb-3">
                  Outgoing Transfers ({detail.outgoing_transactions.length})
                </h3>
                <div className="space-y-1.5 max-h-60 overflow-y-auto text-xs">
                  {detail.outgoing_transactions.map((tx) => (
                    <div key={tx.transaction_id} className="flex items-center justify-between p-2 rounded-lg bg-slate-50/85">
                      <div>
                        <button
                          type="button"
                          onClick={() => setSelectedId(tx.receiver_account_id)}
                          className="font-medium text-[#0A4F55] hover:underline"
                        >
                          → {tx.receiver_account_id}
                        </button>
                        <p className="text-[10px] text-[#0F292E]/55">{tx.transaction_type}</p>
                      </div>
                      <span className="tabular-nums font-semibold">{formatUSD(tx.amount)}</span>
                    </div>
                  ))}
                  {detail.outgoing_transactions.length === 0 && (
                    <p className="text-[#0F292E]/50">No outgoing transfers.</p>
                  )}
                </div>
              </GlassCard>

              <GlassCard>
                <h3 className="text-sm font-semibold text-[#0F292E] mb-3">
                  Incoming Transfers ({detail.incoming_transactions.length})
                </h3>
                <div className="space-y-1.5 max-h-60 overflow-y-auto text-xs">
                  {detail.incoming_transactions.map((tx) => (
                    <div key={tx.transaction_id} className="flex items-center justify-between p-2 rounded-lg bg-slate-50/85">
                      <div>
                        <button
                          type="button"
                          onClick={() => setSelectedId(tx.sender_account_id)}
                          className="font-medium text-[#0A4F55] hover:underline"
                        >
                          ← {tx.sender_account_id}
                        </button>
                        <p className="text-[10px] text-[#0F292E]/55">{tx.transaction_type}</p>
                      </div>
                      <span className="tabular-nums font-semibold">{formatUSD(tx.amount)}</span>
                    </div>
                  ))}
                  {detail.incoming_transactions.length === 0 && (
                    <p className="text-[#0F292E]/50">No incoming transfers.</p>
                  )}
                </div>
              </GlassCard>
            </div>
          </>
        )}
      </div>
    </div>
  );
};
