import React, { useEffect, useState } from "react";
import { GitFork, RefreshCw, Repeat, Search, ShieldAlert, UserCheck, X } from "lucide-react";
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

  // Sparse default display + account search controls
  const [searchInput, setSearchInput] = useState("");
  const [activeSearch, setActiveSearch] = useState("");
  const [maxNodes, setMaxNodes] = useState(12);
  const [onlySuspicious, setOnlySuspicious] = useState(false);

  const loadGraph = async (
    nextMaxNodes = maxNodes,
    nextSearch = activeSearch,
    nextOnlySusp = onlySuspicious
  ) => {
    setLoading(true);
    try {
      const [ov, pat] = await Promise.all([
        api.getGraphOverview(nextMaxNodes, {
          search: nextSearch,
          onlySuspicious: nextOnlySusp,
        }),
        api.getSuspiciousPatterns(),
      ]);
      setOverview(ov);
      setPatterns(pat);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadGraph(maxNodes, activeSearch, onlySuspicious);
  }, [maxNodes, activeSearch, onlySuspicious]);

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

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = searchInput.trim();
    // Automatically allow seeing more counterparties when explicitly searching
    if (cleaned && maxNodes < 24) {
      setMaxNodes(24);
    }
    setActiveSearch(cleaned);
  };

  const handleFocusAccountInGraph = (accountId: string) => {
    setSearchInput(accountId);
    if (maxNodes < 20) {
      setMaxNodes(20);
    }
    setActiveSearch(accountId);
  };

  const handleClearSearch = () => {
    setSearchInput("");
    setActiveSearch("");
    setMaxNodes(12);
    setSelectedNode(null);
  };

  const shownCount = overview?.nodes.length ?? 0;

  return (
    <div className="space-y-5">
      {/* Graph KPI Summary */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Displayed Accounts"
          value={shownCount}
          sublabel={`${(overview?.node_count ?? 0).toLocaleString()} total in network`}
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
          value={(overview?.community_count ?? 0).toLocaleString()}
          sublabel={`${overview?.layering_count ?? 0} layering chains`}
          icon={<UserCheck className="w-5 h-5" />}
        />
      </div>

      {/* Account Search & Graph Density Controls */}
      <GlassCard className="p-3.5 space-y-2.5">
        <form onSubmit={handleSearchSubmit} className="flex flex-wrap items-center gap-2.5">
          <div className="relative flex-1 min-w-[220px]">
            <Search className="w-3.5 h-3.5 text-[#0F292E]/45 absolute left-3 top-2.5" />
            <input
              type="text"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              placeholder="Search bank account ID (e.g. 811ED7DF0, C123...) — comma-separate for multiple"
              className="w-full pl-8 pr-8 py-1.5 rounded-xl bg-white border border-[#0A4F55]/15 text-xs focus:outline-none focus:border-[#0A4F55]"
            />
            {(searchInput || activeSearch) && (
              <button
                type="button"
                onClick={handleClearSearch}
                title="Clear search and return to compact view"
                className="absolute right-2.5 top-2 text-[#0F292E]/45 hover:text-[#0F292E]"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          <button
            type="submit"
            disabled={loading}
            className="px-3.5 py-1.5 rounded-xl bg-[#0A4F55] text-white text-xs font-medium hover:bg-[#07393E] disabled:opacity-50 transition"
          >
            Find Accounts
          </button>

          <select
            value={maxNodes}
            onChange={(e) => setMaxNodes(Number(e.target.value))}
            aria-label="Displayed bank accounts limit"
            className="px-3 py-1.5 rounded-xl bg-white border border-[#0A4F55]/15 text-xs text-[#0F292E]"
          >
            <option value={8}>8 Accounts (Minimal)</option>
            <option value={12}>12 Accounts (Focused)</option>
            <option value={24}>24 Accounts</option>
            <option value={45}>45 Accounts</option>
            <option value={85}>85 Accounts (Dense)</option>
          </select>

          <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white border border-[#0A4F55]/15 text-xs text-[#0F292E] cursor-pointer">
            <input
              type="checkbox"
              checked={onlySuspicious}
              onChange={(e) => setOnlySuspicious(e.target.checked)}
              className="accent-[#0A4F55]"
            />
            Suspicious Only
          </label>

          <button
            type="button"
            onClick={() => loadGraph(maxNodes, activeSearch, onlySuspicious)}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white border border-slate-200 text-xs font-medium text-[#0A4F55] hover:bg-slate-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </form>

        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#0F292E]/65 px-0.5">
          <span>
            {activeSearch ? (
              <>
                Focused on query <strong className="text-[#0A4F55]">“{activeSearch}”</strong> · showing{" "}
                <strong className="tabular-nums">{shownCount}</strong> connected accounts &amp;{" "}
                <strong className="tabular-nums">{overview?.edges.length ?? 0}</strong> edges
              </>
            ) : (
              <>
                Showing top <strong className="tabular-nums">{shownCount}</strong> key bank accounts by
                default. Search an account ID above or click any detected pattern below to expand.
              </>
            )}
          </span>
        </div>
      </GlassCard>

      {/* Interactive Zoomable & Pannable Graph */}
      <NetworkGraphCanvas
        nodes={overview?.nodes || []}
        edges={overview?.edges || []}
        focalNodeId={activeSearch ? overview?.nodes[0]?.id ?? null : null}
        selectedNodeId={selectedNode?.id || null}
        onSelectNode={(n) => setSelectedNode(n)}
      />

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
                    <button
                      type="button"
                      onClick={() => handleFocusAccountInGraph(c.accounts[0])}
                      className="hover:underline text-left"
                    >
                      {c.hop_count}-Hop Cycle · Focus Graph
                    </button>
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
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => handleFocusAccountInGraph(hub.account_id)}
                        className="font-semibold text-[#0A4F55] hover:underline"
                      >
                        {hub.account_id}
                      </button>
                      <button
                        type="button"
                        onClick={() => onInvestigateAccount(hub.account_id)}
                        className="text-[10px] px-1.5 py-0.5 rounded bg-[#0A4F55]/10 text-[#0A4F55] hover:bg-[#0A4F55]/20"
                      >
                        Investigate
                      </button>
                    </div>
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
