import React, { useEffect, useState } from "react";
import { GitFork, RefreshCw, Repeat, ShieldAlert, UserCheck } from "lucide-react";
import { AccountDetailsCard } from "../components/AccountDetailsCard";
import { GlassCard, StatCard, formatUSD } from "../components/BrandLogo";
import { NetworkGraphCanvas } from "../components/NetworkGraphCanvas";
import { api } from "../services/api";
import type {
  AccountDetailResponse,
  GraphNode,
  GraphOverviewResponse,
  SuspiciousPatternsResponse,
} from "../types/api";

interface NetworkPageProps {
  onInvestigateAccount: (accountId: string) => void;
}

export const NetworkPage: React.FC<NetworkPageProps> = ({ onInvestigateAccount }) => {
  const [overview, setOverview] = useState<GraphOverviewResponse | null>(null);
  const [patterns, setPatterns] = useState<SuspiciousPatternsResponse | null>(null);
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [selectedAccountDetail, setSelectedAccountDetail] = useState<AccountDetailResponse | null>(
    null
  );
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [loading, setLoading] = useState(false);

  const loadGraph = async () => {
    setLoading(true);
    try {
      const [ov, pat] = await Promise.all([api.getGraphOverview(85), api.getSuspiciousPatterns()]);
      setOverview(ov);
      setPatterns(pat);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadGraph();
  }, []);

  useEffect(() => {
    if (!selectedNode) {
      setSelectedAccountDetail(null);
      return;
    }
    let active = true;
    setLoadingDetail(true);
    api
      .getAccountDetail(selectedNode.id)
      .then((d) => {
        if (active) setSelectedAccountDetail(d);
      })
      .catch(() => {
        if (active) setSelectedAccountDetail(null);
      })
      .finally(() => {
        if (active) setLoadingDetail(false);
      });
    return () => {
      active = false;
    };
  }, [selectedNode?.id]);

  return (
    <div className="space-y-5">
      {/* Graph KPI Summary */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Graph Accounts"
          value={overview?.node_count ?? 0}
          sublabel={`${overview?.edge_count ?? 0} directed edges`}
          icon={<GitFork className="w-5 h-5" />}
        />
        <StatCard
          label="Circular Rings"
          value={overview?.circular_count ?? 0}
          sublabel="Multi-hop cycle detections"
          tone={(overview?.circular_count ?? 0) > 0 ? "danger" : "good"}
          icon={<Repeat className="w-5 h-5" />}
        />
        <StatCard
          label="Intermediary Hubs"
          value={overview?.intermediary_count ?? 0}
          sublabel="High pass-through accounts"
          tone={(overview?.intermediary_count ?? 0) > 0 ? "warn" : "default"}
          icon={<ShieldAlert className="w-5 h-5" />}
        />
        <StatCard
          label="Communities"
          value={overview?.community_count ?? 0}
          sublabel={`${overview?.layering_count ?? 0} layering chains`}
          icon={<UserCheck className="w-5 h-5" />}
        />
      </div>

      {/* Interactive Physics Graph */}
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2 px-1">
          <p className="text-xs text-[#0F292E]/65">
            Click any account node to inspect complete details (shorter edges indicate higher fraud
            scores).
          </p>
          <button
            type="button"
            onClick={loadGraph}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-white border border-slate-200 text-xs font-medium text-[#0A4F55] hover:bg-slate-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh Graph
          </button>
        </div>

        <NetworkGraphCanvas
          nodes={overview?.nodes || []}
          edges={overview?.edges || []}
          selectedNodeId={selectedNode?.id || null}
          onSelectNode={(n) => setSelectedNode(n)}
        />
      </div>

      {/* Full Account Details Displayed On Click */}
      {(selectedNode || loadingDetail) && (
        <AccountDetailsCard
          detail={selectedAccountDetail}
          fallbackNode={selectedNode}
          loading={loadingDetail}
          onClose={() => {
            setSelectedNode(null);
            setSelectedAccountDetail(null);
          }}
          actionLabel="Open Full Account Investigation"
          onAction={(acctId) => onInvestigateAccount(acctId)}
        />
      )}

      {/* Suspicious Structural Patterns */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GlassCard>
          <h3 className="text-sm font-semibold text-[#0F292E] mb-3">Detected Circular Transactions</h3>
          {(patterns?.circular_patterns || []).length === 0 ? (
            <p className="text-xs text-[#0F292E]/55">No multi-hop circular transfer loops detected in current graph.</p>
          ) : (
            <div className="space-y-2 max-h-60 overflow-y-auto">
              {patterns?.circular_patterns.map((c, idx) => (
                <div key={idx} className="p-3 rounded-xl bg-red-500/6 border border-red-500/15 text-xs">
                  <div className="flex items-center justify-between font-semibold text-red-700">
                    <span>{c.hop_count}-Hop Cycle</span>
                    <span className="tabular-nums">{formatUSD(c.total_amount)}</span>
                  </div>
                  <p className="mt-1 font-mono text-[11px] text-[#0F292E]/80 break-all">
                    {c.accounts.join(" → ")}
                  </p>
                </div>
              ))}
            </div>
          )}
        </GlassCard>

        <GlassCard>
          <h3 className="text-sm font-semibold text-[#0F292E] mb-3">
            Suspicious Intermediary &amp; Layering Accounts
          </h3>
          {(patterns?.intermediary_accounts || []).length === 0 ? (
            <p className="text-xs text-[#0F292E]/55">No high pass-through intermediary accounts flagged.</p>
          ) : (
            <div className="space-y-2 max-h-60 overflow-y-auto">
              {patterns?.intermediary_accounts.slice(0, 12).map((hub) => (
                <div
                  key={hub.account_id}
                  className="flex items-center justify-between p-2.5 rounded-xl bg-slate-50/85 text-xs"
                >
                  <div>
                    <button
                      type="button"
                      onClick={() => onInvestigateAccount(hub.account_id)}
                      className="font-semibold text-[#0A4F55] hover:underline"
                    >
                      {hub.account_id}
                    </button>
                    <p className="text-[11px] text-[#0F292E]/60">
                      In: {hub.in_degree} · Out: {hub.out_degree} · Pass-through {(hub.pass_through_ratio * 100).toFixed(0)}%
                    </p>
                  </div>
                  <span className="tabular-nums font-medium">{formatUSD(hub.total_volume)}</span>
                </div>
              ))}
            </div>
          )}
        </GlassCard>
      </div>
    </div>
  );
};
