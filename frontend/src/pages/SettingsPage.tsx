import React, { useState } from "react";
import { CheckCircle2, Cpu, Database, Save, Sliders, Upload } from "lucide-react";
import { GlassCard } from "../components/BrandLogo";
import type {
  DatasetSummaryResponse,
  HealthResponse,
  RawFileItem,
  ThresholdConfig,
} from "../types/api";

interface SettingsPageProps {
  health: HealthResponse | null;
  datasetSummary: DatasetSummaryResponse | null;
  rawFiles: RawFileItem[];
  thresholds: ThresholdConfig;
  busyAction: string | null;
  onSaveThresholds: (next: Partial<ThresholdConfig>) => Promise<void>;
  onUploadCsv: (file: File, name: string) => Promise<void>;
  onLoadRawSlice: (filename: string, maxRows: number) => Promise<void>;
  onTrainClassical: (includeQuantum: boolean) => Promise<void>;
  onTrainQuantum: (opts: { n_qubits: number; subset_size: number; maxiter: number }) => Promise<void>;
  compactMode: boolean;
  onToggleCompactMode: (next: boolean) => void;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({
  health,
  datasetSummary,
  rawFiles,
  thresholds,
  busyAction,
  onSaveThresholds,
  onUploadCsv,
  onLoadRawSlice,
  onTrainClassical,
  onTrainQuantum,
  compactMode,
  onToggleCompactMode,
}) => {
  const [lowMax, setLowMax] = useState(thresholds.low_max);
  const [medMax, setMedMax] = useState(thresholds.medium_max);
  const [anomThresh, setAnomThresh] = useState(thresholds.anomaly_threshold);
  const [qubits, setQubits] = useState(thresholds.quantum_max_qubits);
  const [subsetSize, setSubsetSize] = useState(thresholds.quantum_subset_size);
  const [maxiter, setMaxiter] = useState(80);

  const [selectedRaw, setSelectedRaw] = useState(rawFiles[0]?.filename || "");
  const [rawMaxRows, setRawMaxRows] = useState(25000);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [datasetName, setDatasetName] = useState("");
  const [apiKey, setApiKey] = useState(
    () => window.localStorage.getItem("finintel_api_key") || ""
  );
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const handleSaveThresholds = async (e: React.FormEvent) => {
    e.preventDefault();
    await onSaveThresholds({
      low_max: lowMax,
      medium_max: medMax,
      anomaly_threshold: anomThresh,
      quantum_max_qubits: qubits,
      quantum_subset_size: subsetSize,
    });
    setSavedNotice("Thresholds saved to backend.");
    setTimeout(() => setSavedNotice(null), 3000);
  };

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Risk Threshold & Model Configuration */}
        <GlassCard>
          <form onSubmit={handleSaveThresholds} className="space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[#0F292E] flex items-center gap-2">
                <Sliders className="w-4 h-4 text-[#0A4F55]" /> Risk Threshold Configuration
              </h3>
              {savedNotice && (
                <span className="text-xs text-emerald-700 inline-flex items-center gap-1">
                  <CheckCircle2 className="w-3.5 h-3.5" /> {savedNotice}
                </span>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
              <label className="space-y-1">
                <span className="text-[#0F292E]/65">Low Risk Max (0–{lowMax})</span>
                <input
                  type="number"
                  min={10}
                  max={60}
                  value={lowMax}
                  onChange={(e) => setLowMax(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl bg-white border border-[#0A4F55]/15"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[#0F292E]/65">Medium Max ({lowMax + 1}–{medMax})</span>
                <input
                  type="number"
                  min={30}
                  max={90}
                  value={medMax}
                  onChange={(e) => setMedMax(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl bg-white border border-[#0A4F55]/15"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[#0F292E]/65">Anomaly Threshold</span>
                <input
                  type="number"
                  step="0.05"
                  min={0.1}
                  max={0.95}
                  value={anomThresh}
                  onChange={(e) => setAnomThresh(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl bg-white border border-[#0A4F55]/15"
                />
              </label>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
              <label className="space-y-1">
                <span className="text-[#0F292E]/65">Quantum Qubits (4–12)</span>
                <input
                  type="number"
                  min={4}
                  max={12}
                  value={qubits}
                  onChange={(e) => setQubits(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl bg-white border border-[#0A4F55]/15"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[#0F292E]/65">Quantum Subset Size</span>
                <input
                  type="number"
                  min={40}
                  max={500}
                  value={subsetSize}
                  onChange={(e) => setSubsetSize(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl bg-white border border-[#0A4F55]/15"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[#0F292E]/65">VQC Max Iterations</span>
                <input
                  type="number"
                  min={15}
                  max={200}
                  value={maxiter}
                  onChange={(e) => setMaxiter(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl bg-white border border-[#0A4F55]/15"
                />
              </label>
            </div>

            <div className="flex flex-wrap gap-2 pt-1">
              <button
                type="submit"
                disabled={busyAction !== null}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#0A4F55] text-white text-xs font-medium hover:bg-[#07393E] disabled:opacity-50"
              >
                <Save className="w-3.5 h-3.5" /> Save Configuration
              </button>
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => onTrainClassical(false)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-[#0A4F55]/20 bg-white text-xs font-medium text-[#0A4F55] hover:bg-[#0A4F55]/8 disabled:opacity-50"
              >
                <Cpu className="w-3.5 h-3.5" />
                {busyAction === "train-classical" ? "Training Classical..." : "Train Classical Suite"}
              </button>
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() =>
                  onTrainQuantum({ n_qubits: qubits, subset_size: subsetSize, maxiter })
                }
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-[#0A4F55]/20 bg-white text-xs font-medium text-[#0A4F55] hover:bg-[#0A4F55]/8 disabled:opacity-50"
              >
                {busyAction === "train-quantum" ? "Training VQC..." : "Train Qiskit VQC"}
              </button>
            </div>
          </form>
        </GlassCard>

        {/* API Connection & Preferences */}
        <GlassCard className="space-y-4">
          <h3 className="text-sm font-semibold text-[#0F292E]">
            API Connection &amp; User Preferences
          </h3>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-slate-50/85">
              <p className="text-[#0F292E]/55">Backend Status</p>
              <p className="font-semibold text-emerald-700 mt-0.5">
                {health?.status === "healthy" ? "Connected (Healthy)" : health?.status || "Checking..."}
              </p>
            </div>
            <div className="p-3 rounded-xl bg-slate-50/85">
              <p className="text-[#0F292E]/55">Database Engine</p>
              <p className="font-semibold text-[#0F292E] mt-0.5">
                {health?.database_backend || datasetSummary?.database_backend || "—"}
              </p>
            </div>
          </div>

          <div className="space-y-1.5 text-xs">
            <label className="text-[#0F292E]/65 block">Optional X-API-Key Header</label>
            <div className="flex gap-2">
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="Only needed if API_AUTH_ENABLED=true"
                className="flex-1 px-3 py-2 rounded-xl bg-white border border-[#0A4F55]/15"
              />
              <button
                type="button"
                onClick={() => {
                  window.localStorage.setItem("finintel_api_key", apiKey);
                  setSavedNotice("API key saved in browser.");
                  setTimeout(() => setSavedNotice(null), 2500);
                }}
                className="px-3 py-2 rounded-xl border border-[#0A4F55]/20 bg-white text-[#0A4F55] font-medium"
              >
                Save Key
              </button>
            </div>
          </div>

          <label className="flex items-center justify-between p-3 rounded-xl bg-slate-50/85 text-xs cursor-pointer">
            <div>
              <p className="font-medium text-[#0F292E]">Compact Dashboard Density</p>
              <p className="text-[#0F292E]/55">Tighter spacing for high-volume monitoring tables</p>
            </div>
            <input
              type="checkbox"
              checked={compactMode}
              onChange={(e) => onToggleCompactMode(e.target.checked)}
              className="w-4 h-4 accent-[#0A4F55]"
            />
          </label>
        </GlassCard>
      </div>

      {/* Dataset Management */}
      <GlassCard className="space-y-4">
        <h3 className="text-sm font-semibold text-[#0F292E] flex items-center gap-2">
          <Database className="w-4 h-4 text-[#0A4F55]" /> Dataset Management (PaySim &amp; IBM AML)
        </h3>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 text-xs">
          {/* Stream Stratified Slice from data/raw/ */}
          <div className="p-4 rounded-xl bg-slate-50/85 space-y-3">
            <p className="font-semibold text-[#0F292E]">Ingest Stratified Slice from data/raw/</p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <select
                value={selectedRaw || rawFiles[0]?.filename || ""}
                onChange={(e) => setSelectedRaw(e.target.value)}
                className="px-3 py-2 rounded-xl bg-white border border-[#0A4F55]/15"
              >
                {rawFiles.map((f) => (
                  <option key={f.filename} value={f.filename}>
                    {f.filename} ({f.size_mb} MB)
                  </option>
                ))}
              </select>
              <input
                type="number"
                min={100}
                max={100000}
                value={rawMaxRows}
                onChange={(e) => setRawMaxRows(Number(e.target.value))}
                placeholder="Rows to load"
                className="px-3 py-2 rounded-xl bg-white border border-[#0A4F55]/15"
              />
            </div>
            <button
              type="button"
              disabled={busyAction !== null || rawFiles.length === 0}
              onClick={() => onLoadRawSlice(selectedRaw || rawFiles[0]?.filename, rawMaxRows)}
              className="px-4 py-2 rounded-xl bg-[#0A4F55] text-white font-medium hover:bg-[#07393E] disabled:opacity-50"
            >
              {busyAction === "load-raw" ? "Streaming CSV..." : "Load Stratified Raw Slice"}
            </button>
          </div>

          {/* Upload CSV (up to 1024 MB) */}
          <div className="p-4 rounded-xl bg-slate-50/85 space-y-3">
            <p className="font-semibold text-[#0F292E]">Upload Transaction CSV (Max 1024 MB)</p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <input
                type="file"
                accept=".csv"
                onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                className="text-xs file:mr-2 file:py-1.5 file:px-3 file:rounded-lg file:border-0 file:bg-[#0A4F55]/10 file:text-[#0A4F55] file:font-medium"
              />
              <input
                type="text"
                value={datasetName}
                onChange={(e) => setDatasetName(e.target.value)}
                placeholder="Dataset label (optional)"
                className="px-3 py-2 rounded-xl bg-white border border-[#0A4F55]/15"
              />
            </div>
            <button
              type="button"
              disabled={!uploadFile || busyAction !== null}
              onClick={() => uploadFile && onUploadCsv(uploadFile, datasetName)}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#0A4F55] text-white font-medium hover:bg-[#07393E] disabled:opacity-50"
            >
              <Upload className="w-3.5 h-3.5" />
              {busyAction === "upload" ? "Uploading..." : "Upload & Ingest CSV"}
            </button>
          </div>
        </div>

        {(datasetSummary?.datasets || []).length > 0 && (
          <>
            <div className="md:hidden space-y-2 pt-2">
              {datasetSummary?.datasets.map((ds) => (
                <div
                  key={ds.id}
                  className="p-3 rounded-xl bg-slate-50/85 border border-[#0A4F55]/10 space-y-1 text-xs tabular-nums"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-[#0F292E] truncate">{ds.name}</span>
                    <span className="uppercase text-[11px] font-medium text-[#0A4F55] shrink-0">
                      {ds.source_format}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#0F292E]/70">
                    {ds.valid_rows.toLocaleString()} rows · {ds.fraud_count.toLocaleString()} fraud/AML
                  </p>
                  <p className="text-[10px] text-[#0F292E]/55">
                    {new Date(ds.created_at).toLocaleString()}
                  </p>
                </div>
              ))}
            </div>

            <div className="hidden md:block overflow-x-auto pt-2">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#0A4F55]/10 text-[#0F292E]/55">
                    <th className="py-2 pr-3 font-medium">Dataset</th>
                    <th className="py-2 px-3 font-medium">Format</th>
                    <th className="py-2 px-3 font-medium">Valid Rows</th>
                    <th className="py-2 px-3 font-medium">Fraud / AML</th>
                    <th className="py-2 pl-3 font-medium">Ingested</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#0A4F55]/8 tabular-nums">
                  {datasetSummary?.datasets.map((ds) => (
                    <tr key={ds.id}>
                      <td className="py-2 pr-3 font-medium">{ds.name}</td>
                      <td className="py-2 px-3 uppercase text-[#0A4F55]">{ds.source_format}</td>
                      <td className="py-2 px-3">{ds.valid_rows.toLocaleString()}</td>
                      <td className="py-2 px-3">{ds.fraud_count.toLocaleString()}</td>
                      <td className="py-2 pl-3 text-[#0F292E]/60">
                        {new Date(ds.created_at).toLocaleString()}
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
