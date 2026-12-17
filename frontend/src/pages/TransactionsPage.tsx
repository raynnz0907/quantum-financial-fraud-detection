import React, { useEffect, useState } from "react";
import { Eye, Filter, Search, X } from "lucide-react";
import { GlassCard, RiskBadge, formatUSD } from "../components/BrandLogo";
import { api } from "../services/api";
import type { TransactionDetailResponse, TransactionItem } from "../types/api";

interface TransactionsPageProps {
  availableTypes: string[];
  onInspectAccount: (accountId: string) => void;
}

export const TransactionsPage: React.FC<TransactionsPageProps> = ({
  availableTypes,
  onInspectAccount,
}) => {
  const [items, setItems] = useState<TransactionItem[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);

  const [txFilter, setTxFilter] = useState("");
  const [senderFilter, setSenderFilter] = useState("");
  const [receiverFilter, setReceiverFilter] = useState("");
  const [typeFilter, setTypeFilter] = useState("ALL");
  const [riskFilter, setRiskFilter] = useState("ALL");
  const [minAmount, setMinAmount] = useState("");
  const [offset, setOffset] = useState(0);
  const limit = 25;

  const [selectedTx, setSelectedTx] = useState<TransactionDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const fetchTransactions = async (nextOffset = offset) => {
    setLoading(true);
    try {
      const res = await api.getTransactions({
        limit,
        offset: nextOffset,
        transaction_id: txFilter,
        sender_account_id: senderFilter,
        receiver_account_id: receiverFilter,
        transaction_type: typeFilter,
        risk_category: riskFilter,
        min_amount: minAmount ? Number(minAmount) : undefined,
      });
      setItems(res.items);
      setTotal(res.total);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchTransactions(0);
    setOffset(0);
  }, [typeFilter, riskFilter]);

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    setOffset(0);
    fetchTransactions(0);
  };

  const openDetail = async (txId: string) => {
    setDetailLoading(true);
    try {
      const detail = await api.getTransactionDetail(txId);
      setSelectedTx(detail);
    } finally {
      setDetailLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Filter Bar */}
      <GlassCard>
        <form onSubmit={handleSearch} className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[#0F292E]/40 absolute left-3 top-2.5" />
            <input
              value={txFilter}
              onChange={(e) => setTxFilter(e.target.value)}
              placeholder="Transaction ID"
              className="w-full pl-8 pr-3 py-2 rounded-xl bg-white/80 border border-[#0A4F55]/15 text-xs focus:outline-none focus:border-[#0A4F55]"
            />
          </div>
          <input
            value={senderFilter}
            onChange={(e) => setSenderFilter(e.target.value)}
            placeholder="Sender Account"
            className="w-full px-3 py-2 rounded-xl bg-white/80 border border-[#0A4F55]/15 text-xs focus:outline-none focus:border-[#0A4F55]"
          />
          <input
            value={receiverFilter}
            onChange={(e) => setReceiverFilter(e.target.value)}
            placeholder="Receiver Account"
            className="w-full px-3 py-2 rounded-xl bg-white/80 border border-[#0A4F55]/15 text-xs focus:outline-none focus:border-[#0A4F55]"
          />
          <input
            type="number"
            min="0"
            value={minAmount}
            onChange={(e) => setMinAmount(e.target.value)}
            placeholder="Min Amount ($)"
            className="w-full px-3 py-2 rounded-xl bg-white/80 border border-[#0A4F55]/15 text-xs focus:outline-none focus:border-[#0A4F55]"
          />
          <select
            value={riskFilter}
            onChange={(e) => setRiskFilter(e.target.value)}
            className="w-full px-3 py-2 rounded-xl bg-white/80 border border-[#0A4F55]/15 text-xs focus:outline-none focus:border-[#0A4F55]"
          >
            <option value="ALL">All Risk Categories</option>
            <option value="SUSPICIOUS">Suspicious Only</option>
            <option value="HIGH">High Risk (70–100)</option>
            <option value="MEDIUM">Medium Risk (40–69)</option>
            <option value="LOW">Low Risk (0–39)</option>
          </select>
          <div className="flex gap-2">
            <select
              value={typeFilter}
              onChange={(e) => setTypeFilter(e.target.value)}
              className="w-full px-2.5 py-2 rounded-xl bg-white/80 border border-[#0A4F55]/15 text-xs focus:outline-none focus:border-[#0A4F55]"
            >
              <option value="ALL">All Types</option>
              {availableTypes.map((txType) => (
                <option key={txType} value={txType}>
                  {txType}
                </option>
              ))}
            </select>
            <button
              type="submit"
              className="px-3.5 py-2 rounded-xl bg-[#0A4F55] text-white text-xs font-medium hover:bg-[#07393E] shrink-0 inline-flex items-center gap-1.5"
            >
              <Filter className="w-3.5 h-3.5" /> Apply
            </button>
          </div>
        </form>
      </GlassCard>

      {/* Transactions Table */}
      <GlassCard>
        <div className="flex items-center justify-between mb-3">
          <p className="text-xs text-[#0F292E]/65">
            Showing <strong className="text-[#0F292E] tabular-nums">{items.length}</strong> of{" "}
            <strong className="text-[#0F292E] tabular-nums">{total.toLocaleString()}</strong> transactions
          </p>
          <div className="flex items-center gap-2 text-xs">
            <button
              type="button"
              disabled={offset === 0 || loading}
              onClick={() => {
                const prev = Math.max(0, offset - limit);
                setOffset(prev);
                fetchTransactions(prev);
              }}
              className="px-3 py-1 rounded-lg border border-[#0A4F55]/15 bg-white/70 disabled:opacity-40"
            >
              Prev
            </button>
            <button
              type="button"
              disabled={offset + limit >= total || loading}
              onClick={() => {
                const next = offset + limit;
                setOffset(next);
                fetchTransactions(next);
              }}
              className="px-3 py-1 rounded-lg border border-[#0A4F55]/15 bg-white/70 disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>

        {/* Mobile Stacked Cards */}
        <div className="md:hidden space-y-2.5">
          {items.map((tx) => (
            <div
              key={tx.transaction_id}
              className="p-3.5 rounded-xl bg-slate-50/85 border border-[#0A4F55]/10 space-y-2.5 text-xs"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <p className="font-mono text-[11px] font-semibold text-[#0A4F55] truncate">
                    {tx.transaction_id}
                  </p>
                  <p className="text-[11px] text-[#0F292E]/55 mt-0.5">
                    {new Date(tx.timestamp).toLocaleString()}
                  </p>
                </div>
                <span className="px-2 py-0.5 rounded-md bg-[#0A4F55]/8 text-[#0A4F55] font-medium shrink-0">
                  {tx.transaction_type}
                </span>
              </div>

              <div className="flex items-center justify-between gap-2">
                <div className="truncate text-[#0F292E]">
                  <button
                    type="button"
                    onClick={() => onInspectAccount(tx.sender_account_id)}
                    className="font-semibold hover:text-[#0A4F55] hover:underline"
                  >
                    {tx.sender_account_id}
                  </button>
                  <span className="mx-1 text-[#0F292E]/40">→</span>
                  <button
                    type="button"
                    onClick={() => onInspectAccount(tx.receiver_account_id)}
                    className="text-[#0F292E]/80 hover:text-[#0A4F55] hover:underline"
                  >
                    {tx.receiver_account_id}
                  </button>
                </div>
                <span className="tabular-nums font-bold text-[#0F292E] shrink-0">
                  {formatUSD(tx.amount)}
                </span>
              </div>

              <div className="flex items-center justify-between gap-2 pt-1">
                <div className="flex items-center gap-2">
                  {tx.risk_score !== null ? (
                    <RiskBadge category={tx.risk_category} score={tx.risk_score} />
                  ) : (
                    <span className="text-[#0F292E]/45">Not scored</span>
                  )}
                  <span
                    className={`font-semibold ${
                      tx.is_suspicious ? "text-red-600" : "text-emerald-600"
                    }`}
                  >
                    {tx.is_suspicious ? "Suspicious" : "Normal"}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => openDetail(tx.transaction_id)}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white border border-[#0A4F55]/15 text-[#0A4F55] font-medium"
                >
                  <Eye className="w-3.5 h-3.5" /> Details
                </button>
              </div>
            </div>
          ))}
          {!loading && items.length === 0 && (
            <p className="py-8 text-center text-[#0F292E]/55">
              No transactions match the current filter criteria.
            </p>
          )}
        </div>

        {/* Desktop Table */}
        <div className="hidden md:block overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#0A4F55]/10 text-[#0F292E]/55">
                <th className="py-2.5 pr-3 font-medium">Transaction ID</th>
                <th className="py-2.5 px-3 font-medium">Sender</th>
                <th className="py-2.5 px-3 font-medium">Receiver</th>
                <th className="py-2.5 px-3 font-medium">Type</th>
                <th className="py-2.5 px-3 font-medium">Amount</th>
                <th className="py-2.5 px-3 font-medium">Timestamp</th>
                <th className="py-2.5 px-3 font-medium">Risk Score</th>
                <th className="py-2.5 px-3 font-medium">Label</th>
                <th className="py-2.5 pl-3 text-right font-medium">Inspect</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#0A4F55]/8">
              {items.map((tx) => (
                <tr key={tx.transaction_id} className="hover:bg-[#0A4F55]/[0.03] transition">
                  <td className="py-2.5 pr-3 font-mono text-[11px] text-[#0A4F55]">{tx.transaction_id}</td>
                  <td className="py-2.5 px-3">
                    <button
                      type="button"
                      onClick={() => onInspectAccount(tx.sender_account_id)}
                      className="font-medium hover:text-[#0A4F55] hover:underline"
                    >
                      {tx.sender_account_id}
                    </button>
                  </td>
                  <td className="py-2.5 px-3">
                    <button
                      type="button"
                      onClick={() => onInspectAccount(tx.receiver_account_id)}
                      className="text-[#0F292E]/80 hover:text-[#0A4F55] hover:underline"
                    >
                      {tx.receiver_account_id}
                    </button>
                  </td>
                  <td className="py-2.5 px-3">
                    <span className="px-2 py-0.5 rounded-md bg-[#0A4F55]/8 text-[#0A4F55] font-medium">
                      {tx.transaction_type}
                    </span>
                  </td>
                  <td className="py-2.5 px-3 tabular-nums font-medium">{formatUSD(tx.amount)}</td>
                  <td className="py-2.5 px-3 text-[#0F292E]/65 tabular-nums">
                    {new Date(tx.timestamp).toLocaleString()}
                  </td>
                  <td className="py-2.5 px-3">
                    {tx.risk_score !== null ? (
                      <RiskBadge category={tx.risk_category} score={tx.risk_score} />
                    ) : (
                      <span className="text-[#0F292E]/45">Not scored</span>
                    )}
                  </td>
                  <td className="py-2.5 px-3">
                    {tx.is_suspicious ? (
                      <span className="text-red-600 font-semibold">Suspicious</span>
                    ) : (
                      <span className="text-emerald-600 font-medium">Normal</span>
                    )}
                  </td>
                  <td className="py-2.5 pl-3 text-right">
                    <button
                      type="button"
                      onClick={() => openDetail(tx.transaction_id)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white border border-[#0A4F55]/15 hover:bg-[#0A4F55]/8 text-[#0A4F55]"
                    >
                      <Eye className="w-3.5 h-3.5" /> Details
                    </button>
                  </td>
                </tr>
              ))}
              {!loading && items.length === 0 && (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-[#0F292E]/55">
                    No transactions match the current filter criteria.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </GlassCard>

      {/* Transaction Explanation Drawer/Modal */}
      {(selectedTx || detailLoading) && (
        <div className="fixed inset-0 z-50 bg-[#0F292E]/25 backdrop-blur-xs flex items-center justify-end p-0 sm:p-4">
          <div className="glass-panel w-full sm:max-w-lg h-full sm:h-auto sm:max-h-[90vh] rounded-none sm:rounded-2xl overflow-y-auto p-5 sm:p-6 space-y-5 bg-white/95">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-[11px] uppercase tracking-wider text-[#0A4F55] font-semibold">
                  Transaction Explainability
                </p>
                <h3 className="text-base font-bold text-[#0F292E] font-mono">
                  {selectedTx?.transaction_id || "Loading..."}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setSelectedTx(null)}
                className="p-1.5 rounded-lg hover:bg-[#0A4F55]/10"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {selectedTx && (
              <>
                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div className="p-3 rounded-xl bg-slate-50/85">
                    <p className="text-[#0F292E]/55">Sender</p>
                    <p className="font-semibold text-[#0F292E] mt-0.5">{selectedTx.sender_account_id}</p>
                  </div>
                  <div className="p-3 rounded-xl bg-slate-50/85">
                    <p className="text-[#0F292E]/55">Receiver</p>
                    <p className="font-semibold text-[#0F292E] mt-0.5">{selectedTx.receiver_account_id}</p>
                  </div>
                  <div className="p-3 rounded-xl bg-slate-50/85">
                    <p className="text-[#0F292E]/55">Amount</p>
                    <p className="font-semibold text-[#0F292E] mt-0.5 tabular-nums">
                      {formatUSD(selectedTx.amount)}
                    </p>
                  </div>
                  <div className="p-3 rounded-xl bg-slate-50/85">
                    <p className="text-[#0F292E]/55">Unified Risk</p>
                    <div className="mt-1">
                      <RiskBadge category={selectedTx.risk_category} score={selectedTx.risk_score} />
                    </div>
                  </div>
                </div>

                {selectedTx.alert && (
                  <div className="space-y-2">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-[#0F292E]/60">
                      Reasons Flagged
                    </h4>
                    <ul className="space-y-1.5 text-xs">
                      {selectedTx.alert.reasons.map((r, i) => (
                        <li key={i} className="px-3 py-2 rounded-lg bg-amber-500/10 text-amber-900 border border-amber-500/20">
                          {r}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {selectedTx.alert?.explanation?.shap_top_features &&
                  selectedTx.alert.explanation.shap_top_features.length > 0 && (
                    <div className="space-y-2">
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-[#0F292E]/60">
                        SHAP Feature Attributions
                      </h4>
                      <div className="space-y-1.5">
                        {selectedTx.alert.explanation.shap_top_features.map((f) => (
                          <div
                            key={f.feature}
                            className="flex items-center justify-between text-xs px-3 py-1.5 rounded-lg bg-slate-50/85"
                          >
                            <span className="font-mono text-[#0F292E]">{f.feature}</span>
                            <span
                              className={`tabular-nums font-semibold ${
                                f.shap_value >= 0 ? "text-red-600" : "text-emerald-600"
                              }`}
                            >
                              {f.shap_value >= 0 ? "+" : ""}
                              {f.shap_value.toFixed(4)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                {selectedTx.model_predictions.length > 0 && (
                  <div className="space-y-2">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-[#0F292E]/60">
                      Model Signals
                    </h4>
                    <div className="space-y-1.5 text-xs">
                      {selectedTx.model_predictions.map((mp) => (
                        <div
                          key={mp.model_name}
                          className="flex items-center justify-between px-3 py-2 rounded-lg border border-[#0A4F55]/10"
                        >
                          <div>
                            <span className="font-medium text-[#0F292E]">{mp.model_name}</span>
                            <span className="ml-2 text-[10px] text-[#0F292E]/50">{mp.execution_backend}</span>
                          </div>
                          <span className="tabular-nums font-semibold text-[#0A4F55]">
                            {mp.probability_score !== null
                              ? `${(mp.probability_score * 100).toFixed(1)}%`
                              : mp.anomaly_score !== null
                              ? `anom ${(mp.anomaly_score * 100).toFixed(1)}%`
                              : "—"}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
