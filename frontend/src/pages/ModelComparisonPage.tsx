import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { GlassCard } from "../components/BrandLogo";
import type { ModelPerformanceResponse } from "../types/api";

interface ModelComparisonPageProps {
  performance: ModelPerformanceResponse | null;
}

export const ModelComparisonPage: React.FC<ModelComparisonPageProps> = ({ performance }) => {
  const models = performance?.models || [];
  const summary = performance?.comparison_summary;

  if (!performance?.trained || models.length === 0) {
    return (
      <GlassCard className="py-14 text-center text-sm text-[#0F292E]/55">
        No trained model benchmarks found. Train models in Settings &amp; Configuration or run the raw training pipeline.
      </GlassCard>
    );
  }

  const metricChartData = models.map((m) => ({
    name: m.model_name.replace("_", " "),
    Accuracy: Number((m.accuracy * 100).toFixed(1)),
    Precision: Number((m.precision * 100).toFixed(1)),
    Recall: Number((m.recall * 100).toFixed(1)),
    F1: Number((m.f1_score * 100).toFixed(1)),
    ROC_AUC: m.roc_auc !== null ? Number((m.roc_auc * 100).toFixed(1)) : 0,
  }));

  const timingData = models.map((m) => ({
    name: m.model_name.replace("_", " "),
    TrainingSec: m.training_time_sec,
    PredictionSec: m.prediction_time_sec,
  }));

  return (
    <div className="space-y-5">
      {summary && (
        <GlassCard className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-[11px] uppercase tracking-wider text-[#0A4F55] font-semibold">
              Classical vs. Quantum Experimental Verdict
            </p>
            <p className="text-sm text-[#0F292E] mt-1">{summary.summary_note}</p>
          </div>
          <span
            className={`px-3 py-1 rounded-full text-xs font-semibold border ${
              summary.quantum_advantage_observed
                ? "bg-emerald-500/12 text-emerald-700 border-emerald-500/25"
                : "bg-[#0A4F55]/8 text-[#0A4F55] border-[#0A4F55]/15"
            }`}
          >
            {summary.quantum_advantage_observed
              ? "Quantum PR-AUC Advantage Observed"
              : `Best Classical: ${summary.best_classical_model || "—"}`}
          </span>
        </GlassCard>
      )}

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GlassCard>
          <h3 className="text-sm font-semibold text-[#0F292E] mb-1">
            Classification Metrics (%)
          </h3>
          <p className="text-xs text-[#0F292E]/55 mb-4">
            Random Forest, XGBoost, Logistic Regression, Isolation Forest &amp; VQC
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metricChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(10,79,85,0.08)" />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: "#0F292E" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: "#4B6368" }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "rgba(255,255,255,0.94)",
                    borderRadius: 12,
                    border: "1px solid rgba(10,79,85,0.15)",
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Accuracy" fill="#0A4F55" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Precision" fill="#5D878C" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Recall" fill="#0E9F6E" radius={[4, 4, 0, 0]} />
                <Bar dataKey="F1" fill="#D97706" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h3 className="text-sm font-semibold text-[#0F292E] mb-1">
            Compute Latency (Seconds)
          </h3>
          <p className="text-xs text-[#0F292E]/55 mb-4">
            Training &amp; inference time (note Qiskit Aer CPU simulation overhead)
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={timingData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(10,79,85,0.08)" />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: "#0F292E" }} />
                <YAxis tick={{ fontSize: 10, fill: "#4B6368" }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "rgba(255,255,255,0.94)",
                    borderRadius: 12,
                    border: "1px solid rgba(10,79,85,0.15)",
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="TrainingSec" name="Training (s)" fill="#0A4F55" radius={[4, 4, 0, 0]} />
                <Bar dataKey="PredictionSec" name="Prediction (s)" fill="#88AEB3" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Metrics Cards (Mobile) & Table (Desktop) */}
      <GlassCard>
        <h3 className="text-sm font-semibold text-[#0F292E] mb-3">Side-by-Side Evaluation Table</h3>

        <div className="md:hidden space-y-2.5">
          {models.map((m) => (
            <div
              key={m.model_name}
              className="p-3.5 rounded-xl bg-slate-50/85 border border-[#0A4F55]/10 space-y-2 text-xs tabular-nums"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-[#0F292E]">{m.model_name}</span>
                <span className="px-2 py-0.5 rounded-md bg-[#0A4F55]/8 text-[#0A4F55] font-medium">
                  {m.model_type}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-2 text-[11px]">
                <div>
                  <span className="text-[#0F292E]/55 block">Accuracy</span>
                  <span className="font-semibold">{(m.accuracy * 100).toFixed(2)}%</span>
                </div>
                <div>
                  <span className="text-[#0F292E]/55 block">Precision</span>
                  <span className="font-semibold">{(m.precision * 100).toFixed(2)}%</span>
                </div>
                <div>
                  <span className="text-[#0F292E]/55 block">Recall</span>
                  <span className="font-semibold text-[#0A4F55]">{(m.recall * 100).toFixed(2)}%</span>
                </div>
                <div>
                  <span className="text-[#0F292E]/55 block">F1-Score</span>
                  <span className="font-semibold">{(m.f1_score * 100).toFixed(2)}%</span>
                </div>
                <div>
                  <span className="text-[#0F292E]/55 block">ROC-AUC</span>
                  <span className="font-semibold">{m.roc_auc !== null ? m.roc_auc.toFixed(4) : "—"}</span>
                </div>
                <div>
                  <span className="text-[#0F292E]/55 block">PR-AUC</span>
                  <span className="font-semibold">{m.pr_auc !== null ? m.pr_auc.toFixed(4) : "—"}</span>
                </div>
              </div>
              <p className="text-[11px] text-[#0F292E]/60">
                Train: {m.training_time_sec.toFixed(3)}s · Predict: {m.prediction_time_sec.toFixed(4)}s
              </p>
            </div>
          ))}
        </div>

        <div className="hidden md:block overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#0A4F55]/10 text-[#0F292E]/55">
                <th className="py-2.5 pr-3 font-medium">Model</th>
                <th className="py-2.5 px-3 font-medium">Type</th>
                <th className="py-2.5 px-3 font-medium">Accuracy</th>
                <th className="py-2.5 px-3 font-medium">Precision</th>
                <th className="py-2.5 px-3 font-medium">Recall</th>
                <th className="py-2.5 px-3 font-medium">F1-Score</th>
                <th className="py-2.5 px-3 font-medium">ROC-AUC</th>
                <th className="py-2.5 px-3 font-medium">PR-AUC</th>
                <th className="py-2.5 px-3 font-medium">Train (s)</th>
                <th className="py-2.5 pl-3 font-medium">Predict (s)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#0A4F55]/8 tabular-nums">
              {models.map((m) => (
                <tr key={m.model_name} className="hover:bg-[#0A4F55]/[0.03]">
                  <td className="py-2.5 pr-3 font-semibold text-[#0F292E]">{m.model_name}</td>
                  <td className="py-2.5 px-3">
                    <span className="px-2 py-0.5 rounded-md bg-[#0A4F55]/8 text-[#0A4F55]">
                      {m.model_type}
                    </span>
                  </td>
                  <td className="py-2.5 px-3">{(m.accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3">{(m.precision * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3 font-semibold text-[#0A4F55]">{(m.recall * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3">{(m.f1_score * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3">{m.roc_auc !== null ? m.roc_auc.toFixed(4) : "—"}</td>
                  <td className="py-2.5 px-3">{m.pr_auc !== null ? m.pr_auc.toFixed(4) : "—"}</td>
                  <td className="py-2.5 px-3">{m.training_time_sec.toFixed(3)}</td>
                  <td className="py-2.5 pl-3">{m.prediction_time_sec.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </GlassCard>

      {/* Confusion Matrices */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {models.map((m) => (
          <GlassCard key={m.model_name} className="space-y-3">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-bold uppercase tracking-wider text-[#0A4F55]">
                {m.model_name}
              </h4>
              <span className="text-[11px] text-[#0F292E]/55">
                Support: {m.support_positive + m.support_negative}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-2 text-center text-xs tabular-nums">
              <div className="p-2.5 rounded-xl bg-emerald-500/10 border border-emerald-500/20">
                <p className="text-[10px] text-emerald-800">TN (Normal)</p>
                <p className="text-base font-bold text-emerald-700">{m.confusion_matrix.tn}</p>
              </div>
              <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/20">
                <p className="text-[10px] text-amber-800">FP (False Alarm)</p>
                <p className="text-base font-bold text-amber-700">{m.confusion_matrix.fp}</p>
              </div>
              <div className="p-2.5 rounded-xl bg-red-500/10 border border-red-500/20">
                <p className="text-[10px] text-red-800">FN (Missed Fraud)</p>
                <p className="text-base font-bold text-red-700">{m.confusion_matrix.fn}</p>
              </div>
              <div className="p-2.5 rounded-xl bg-[#0A4F55]/10 border border-[#0A4F55]/20">
                <p className="text-[10px] text-[#0A4F55]">TP (Caught Fraud)</p>
                <p className="text-base font-bold text-[#0A4F55]">{m.confusion_matrix.tp}</p>
              </div>
            </div>
          </GlassCard>
        ))}
      </div>
    </div>
  );
};
