import React from "react";
import { Cpu, Play, Sparkles } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { GlassCard, StatCard } from "../components/BrandLogo";
import { QuantumCircuitDiagram } from "../components/QuantumCircuitDiagram";
import type { ModelPerformanceResponse } from "../types/api";

interface QuantumAnalysisPageProps {
  performance: ModelPerformanceResponse | null;
  busyAction: string | null;
  onTrainQuantum: () => void;
}

export const QuantumAnalysisPage: React.FC<QuantumAnalysisPageProps> = ({
  performance,
  busyAction,
  onTrainQuantum,
}) => {
  const vqcModel = performance?.models.find(
    (m) => m.model_name === "quantum_vqc" || m.model_name === "vqc_quantum"
  );
  const qDetails = performance?.quantum_details;
  const cInfo = qDetails?.circuit_info;

  const lossData = (qDetails?.loss_history || []).map((loss, idx) => ({
    iteration: idx + 1,
    loss,
  }));

  const gateEntries = Object.entries(cInfo?.transpiled_gate_counts || {});

  return (
    <div className="space-y-5">
      {/* Simulator Status Banner */}
      <GlassCard className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-start gap-3">
          <div className="p-2.5 rounded-xl bg-[#0A4F55]/10 text-[#0A4F55]">
            <Cpu className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <h3 className="text-sm font-semibold text-[#0F292E]">
                Quantum Simulator Status: {performance?.quantum_status || "not_trained"}
              </h3>
              <span className="px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-[#0A4F55]/10 text-[#0A4F55]">
                Local Classical Simulation · No Physical QPU Required
              </span>
            </div>
            <p className="text-xs text-[#0F292E]/65 mt-1">
              {cInfo?.simulator_device || "Qiskit AerSimulator + SamplerV2"} ·{" "}
              {qDetails
                ? `${qDetails.n_qubits} qubits · ${cInfo?.shots ?? 1024} shots · ${cInfo?.optimizer ?? "COBYLA"} optimizer`
                : "Train VQC on ingested database transactions to generate quantum circuit metrics."}
            </p>
          </div>
        </div>

        <button
          type="button"
          disabled={busyAction !== null}
          onClick={onTrainQuantum}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#0A4F55] text-white text-xs font-medium hover:bg-[#07393E] disabled:opacity-50 transition"
        >
          <Play className="w-3.5 h-3.5" />
          {busyAction === "train-quantum" ? "Training VQC on Aer..." : "Train VQC on Stored Data"}
        </button>
      </GlassCard>

      {!vqcModel || !qDetails ? (
        <GlassCard className="py-12 text-center text-sm text-[#0F292E]/55">
          No Qiskit Aer VQC metrics found yet. Train the VQC model above or run `ml.train_raw_datasets`.
        </GlassCard>
      ) : (
        <>
          {/* Quantum Classification Metrics */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
            <StatCard label="VQC Accuracy" value={`${(vqcModel.accuracy * 100).toFixed(2)}%`} />
            <StatCard label="VQC Recall" value={`${(vqcModel.recall * 100).toFixed(2)}%`} tone="good" />
            <StatCard label="VQC Precision" value={`${(vqcModel.precision * 100).toFixed(2)}%`} />
            <StatCard
              label="ROC-AUC"
              value={vqcModel.roc_auc !== null ? vqcModel.roc_auc.toFixed(4) : "—"}
            />
            <StatCard
              label="PR-AUC"
              value={vqcModel.pr_auc !== null ? vqcModel.pr_auc.toFixed(4) : "—"}
              sublabel={`Train ${vqcModel.training_time_sec}s · Pred ${vqcModel.prediction_time_sec}s`}
            />
          </div>

          {/* Quantum Circuit Diagram */}
          <GlassCard className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[#0F292E]">
                  Variational Quantum Circuit Architecture
                </h3>
                <p className="text-xs text-[#0F292E]/55">
                  {cInfo?.feature_map?.name || "ZZFeatureMap"} ({cInfo?.feature_map?.reps ?? 2} reps) →{" "}
                  {cInfo?.ansatz?.name || "RealAmplitudes"} ({cInfo?.ansatz?.reps ?? 2} reps,{" "}
                  {cInfo?.ansatz?.num_parameters ?? 12} trainable parameters) · Transpiled Depth{" "}
                  {cInfo?.transpiled_circuit_depth ?? "—"}
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {qDetails.selected_features.map((feat, idx) => (
                  <span
                    key={feat}
                    className="px-2.5 py-0.5 rounded-full text-[11px] bg-[#0A4F55]/8 text-[#0A4F55] font-mono"
                  >
                    q[{idx}]: {feat}
                  </span>
                ))}
              </div>
            </div>

            <QuantumCircuitDiagram
              nQubits={qDetails.n_qubits}
              selectedFeatures={qDetails.selected_features}
              featureMapReps={cInfo?.feature_map?.reps ?? 2}
              ansatzReps={cInfo?.ansatz?.reps ?? 2}
              entanglement={cInfo?.feature_map?.entanglement || "linear"}
            />
          </GlassCard>

          {/* Loss Curve & Training / Gate Details */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <GlassCard className="lg:col-span-2">
              <h3 className="text-sm font-semibold text-[#0F292E] mb-1">
                VQC Objective Loss Convergence ({cInfo?.optimizer || "COBYLA"})
              </h3>
              <p className="text-xs text-[#0F292E]/55 mb-4">
                Cross-entropy objective across {lossData.length} simulator evaluations (
                {cInfo?.initial_loss?.toFixed(4)} → {cInfo?.final_loss?.toFixed(4)})
              </p>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={lossData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(10,79,85,0.08)" />
                    <XAxis dataKey="iteration" tick={{ fontSize: 10, fill: "#4B6368" }} />
                    <YAxis tick={{ fontSize: 10, fill: "#4B6368" }} domain={["auto", "auto"]} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "rgba(255,255,255,0.92)",
                        borderRadius: 12,
                        border: "1px solid rgba(10,79,85,0.15)",
                        fontSize: 12,
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="loss"
                      stroke="#0A4F55"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>

            <GlassCard className="space-y-4">
              <div>
                <h3 className="text-sm font-semibold text-[#0F292E] flex items-center gap-1.5">
                  <Sparkles className="w-4 h-4 text-[#0A4F55]" /> Training &amp; Gate Summary
                </h3>
                <div className="mt-3 space-y-2 text-xs">
                  <div className="flex justify-between py-1 border-b border-[#0A4F55]/8">
                    <span className="text-[#0F292E]/60">Training Subset</span>
                    <span className="font-semibold tabular-nums">
                      {qDetails.quantum_subset_rows} rows ({qDetails.subset_fraud_count} fraud)
                    </span>
                  </div>
                  <div className="flex justify-between py-1 border-b border-[#0A4F55]/8">
                    <span className="text-[#0F292E]/60">Shots per Circuit</span>
                    <span className="font-semibold tabular-nums">{cInfo?.shots ?? 1024}</span>
                  </div>
                  <div className="flex justify-between py-1 border-b border-[#0A4F55]/8">
                    <span className="text-[#0F292E]/60">Confusion (TP / FP / FN / TN)</span>
                    <span className="font-semibold tabular-nums">
                      {vqcModel.confusion_matrix.tp} / {vqcModel.confusion_matrix.fp} /{" "}
                      {vqcModel.confusion_matrix.fn} / {vqcModel.confusion_matrix.tn}
                    </span>
                  </div>
                </div>
              </div>

              <div>
                <p className="text-xs font-semibold text-[#0F292E]/70 mb-2">Transpiled Gate Counts</p>
                <div className="flex flex-wrap gap-1.5">
                  {gateEntries.map(([gate, cnt]) => (
                    <span
                      key={gate}
                      className="px-2.5 py-1 rounded-lg bg-slate-50/85 text-xs font-mono text-[#0F292E]"
                    >
                      {gate}: {cnt}
                    </span>
                  ))}
                </div>
              </div>

              <div>
                <p className="text-xs font-semibold text-[#0F292E]/70 mb-1.5">Simulator Limitations</p>
                <ul className="space-y-1 text-[11px] text-[#0F292E]/65 list-disc pl-4">
                  {qDetails.limitations.map((lim, i) => (
                    <li key={i}>{lim}</li>
                  ))}
                </ul>
              </div>
            </GlassCard>
          </div>
        </>
      )}
    </div>
  );
};
