import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Atom,
  BarChart3,
  FileBarChart2,
  GitFork,
  LayoutDashboard,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Settings,
  UserSearch,
  X,
} from "lucide-react";
import { FinintelLogo } from "./components/BrandLogo";
import { AccountInvestigationPage } from "./pages/AccountInvestigationPage";
import { AlertsPage } from "./pages/AlertsPage";
import { ModelComparisonPage } from "./pages/ModelComparisonPage";
import { NetworkPage } from "./pages/NetworkPage";
import { OverviewPage } from "./pages/OverviewPage";
import { QuantumAnalysisPage } from "./pages/QuantumAnalysisPage";
import { ReportsPage } from "./pages/ReportsPage";
import { SettingsPage } from "./pages/SettingsPage";
import { TransactionsPage } from "./pages/TransactionsPage";
import { api } from "./services/api";
import type {
  DatasetSummaryResponse,
  DetectionSummaryResponse,
  FraudAlertItem,
  HealthResponse,
  ModelPerformanceResponse,
  RawFileItem,
  ThresholdConfig,
} from "./types/api";

interface NavItem {
  id: string;
  label: string;
  icon: React.ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Overview Dashboard", icon: <LayoutDashboard className="w-4 h-4" /> },
  { id: "transactions", label: "Transaction Monitoring", icon: <Activity className="w-4 h-4" /> },
  { id: "network", label: "Network Analysis", icon: <GitFork className="w-4 h-4" /> },
  { id: "alerts", label: "Fraud Alerts", icon: <AlertTriangle className="w-4 h-4" /> },
  { id: "accounts", label: "Account Investigation", icon: <UserSearch className="w-4 h-4" /> },
  { id: "quantum", label: "Quantum ML Analysis", icon: <Atom className="w-4 h-4" /> },
  { id: "comparison", label: "Model Comparison", icon: <BarChart3 className="w-4 h-4" /> },
  { id: "reports", label: "Reports & Analytics", icon: <FileBarChart2 className="w-4 h-4" /> },
  { id: "settings", label: "Settings & Config", icon: <Settings className="w-4 h-4" /> },
];

export function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const mainScrollRef = useRef<HTMLElement | null>(null);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(
    () => window.localStorage.getItem("finintel_sidebar_collapsed") === "true"
  );
  const [investigatedAccountId, setInvestigatedAccountId] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [datasetSummary, setDatasetSummary] = useState<DatasetSummaryResponse | null>(null);
  const [detectionSummary, setDetectionSummary] = useState<DetectionSummaryResponse | null>(null);
  const [recentAlerts, setRecentAlerts] = useState<FraudAlertItem[]>([]);
  const [performance, setPerformance] = useState<ModelPerformanceResponse | null>(null);
  const [rawFiles, setRawFiles] = useState<RawFileItem[]>([]);
  const [thresholds, setThresholds] = useState<ThresholdConfig>({
    low_max: 39,
    medium_max: 69,
    anomaly_threshold: 0.65,
    quantum_max_qubits: 8,
    quantum_subset_size: 400,
  });

  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ type: "ok" | "err"; text: string } | null>(null);
  const [compactMode, setCompactMode] = useState(
    () => window.localStorage.getItem("finintel_compact") === "true"
  );

  const notify = (type: "ok" | "err", text: string) => {
    setBanner({ type, text });
    setTimeout(() => setBanner(null), 5000);
  };

  const refreshAll = useCallback(async () => {
    try {
      const [h, ds, det, alerts, perf, raw, cfg] = await Promise.all([
        api.getHealth(),
        api.getDatasetSummary(),
        api.getDetectionSummary(),
        api.getAlerts({ limit: 50 }),
        api.getModelPerformance(),
        api.getRawFiles(),
        api.getDetectionConfig(),
      ]);
      setHealth(h);
      setDatasetSummary(ds);
      setDetectionSummary(det);
      setRecentAlerts(alerts.items);
      setPerformance(perf);
      setRawFiles(raw.files);
      setThresholds(cfg);
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Failed to reach backend API.");
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    mainScrollRef.current?.scrollTo({ top: 0 });
  }, [activeTab]);

  const handleNavigate = (tab: string, context?: { accountId?: string }) => {
    if (context?.accountId) {
      setInvestigatedAccountId(context.accountId);
    }
    setActiveTab(tab);
    setMobileNavOpen(false);
  };

  const handleLoadRaw = async (filename: string, maxRows = 25000) => {
    setBusyAction("load-raw");
    try {
      const res = await api.loadRawDataset({ filename, max_rows: maxRows, is_synthetic: false });
      notify("ok", `Ingested ${res.inserted_transactions.toLocaleString()} transactions from ${filename}.`);
      await refreshAll();
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Failed to ingest raw dataset.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleUploadCsv = async (file: File, name: string) => {
    setBusyAction("upload");
    try {
      const res = await api.uploadDataset(file, name || undefined, true);
      notify("ok", `Uploaded ${res.inserted_transactions.toLocaleString()} transactions.`);
      await refreshAll();
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "CSV upload failed.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunDetection = async () => {
    setBusyAction("run-detection");
    try {
      const res = await api.runDetection();
      notify(
        "ok",
        `Scored ${res.transactions_scored.toLocaleString()} transactions · ${res.alerts_generated} alerts generated.`
      );
      await refreshAll();
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Risk detection failed.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleTrainClassical = async (includeQuantum: boolean) => {
    setBusyAction("train-classical");
    try {
      await api.trainModels({ test_size: 0.2, tune_hyperparameters: false, include_quantum: includeQuantum });
      notify("ok", "Trained Random Forest, XGBoost, Logistic Regression, and Isolation Forest.");
      await refreshAll();
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Classical training failed.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleTrainQuantum = async (opts?: { n_qubits?: number; subset_size?: number; maxiter?: number }) => {
    setBusyAction("train-quantum");
    try {
      await api.trainQuantumModel({
        n_qubits: opts?.n_qubits ?? thresholds.quantum_max_qubits,
        subset_size: opts?.subset_size ?? thresholds.quantum_subset_size,
        maxiter: opts?.maxiter ?? 80,
        shots: 1024,
        selection_method: "mutual_info",
      });
      notify("ok", "Qiskit Aer VQC training and evaluation completed.");
      await refreshAll();
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Quantum VQC training failed.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleSaveThresholds = async (next: Partial<ThresholdConfig>) => {
    try {
      const updated = await api.updateDetectionConfig(next);
      setThresholds(updated);
      notify("ok", "Updated risk scoring and quantum configuration.");
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Failed to save thresholds.");
    }
  };

  const activeNav = NAV_ITEMS.find((n) => n.id === activeTab);
  const transactionTypes = Object.keys(datasetSummary?.transaction_type_breakdown || {}).sort();

  const toggleSidebarCollapsed = () => {
    setSidebarCollapsed((prev) => {
      const next = !prev;
      window.localStorage.setItem("finintel_sidebar_collapsed", String(next));
      return next;
    });
  };

  return (
    <div className="h-dvh overflow-hidden flex text-[#0F292E]">
      {/* Mobile Drawer Backdrop */}
      {mobileNavOpen && (
        <div
          className="fixed inset-0 z-30 bg-[#0F292E]/30 backdrop-blur-sm lg:hidden"
          onClick={() => setMobileNavOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Subtle Glass Collapsible Sidebar Navigation */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 p-3 sm:p-4 transition-all duration-200 ease-out lg:static lg:h-full lg:translate-x-0 shrink-0 ${
          mobileNavOpen ? "translate-x-0 w-72" : "-translate-x-full w-72"
        } ${sidebarCollapsed ? "lg:w-[96px]" : "lg:w-64"}`}
      >
        <div
          className={`glass-panel h-full flex flex-col justify-between overflow-y-auto ${
            sidebarCollapsed ? "p-3.5 lg:px-2.5 lg:py-4" : "p-3.5"
          }`}
        >
          <div className="space-y-5">
            <div
              className={`flex items-center pt-1 ${
                sidebarCollapsed
                  ? "justify-between lg:flex-col lg:items-center lg:gap-2.5"
                  : "justify-between px-1"
              }`}
            >
              <div className={sidebarCollapsed ? "lg:hidden" : ""}>
                <FinintelLogo />
              </div>
              {sidebarCollapsed && (
                <button
                  type="button"
                  onClick={toggleSidebarCollapsed}
                  title="Expand FININTEL sidebar"
                  className="hidden lg:flex items-center justify-center rounded-xl p-1 hover:bg-[#0A4F55]/8 transition"
                >
                  <FinintelLogo compact />
                </button>
              )}

              {/* Desktop Collapse Toggle */}
              <button
                type="button"
                onClick={toggleSidebarCollapsed}
                title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
                className={`hidden lg:inline-flex items-center justify-center rounded-lg text-[#0A4F55]/75 hover:text-[#0A4F55] hover:bg-[#0A4F55]/10 transition ${
                  sidebarCollapsed ? "w-9 h-8" : "p-1.5"
                }`}
              >
                {sidebarCollapsed ? (
                  <PanelLeftOpen className="w-4 h-4" />
                ) : (
                  <PanelLeftClose className="w-4 h-4" />
                )}
              </button>

              {/* Mobile Close Button */}
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                className="lg:hidden p-1.5 rounded-lg hover:bg-[#0A4F55]/10"
                aria-label="Close navigation menu"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <nav className="space-y-1.5">
              {NAV_ITEMS.map((item) => {
                const active = activeTab === item.id;
                const openAlerts = detectionSummary?.open_alerts ?? 0;
                return (
                  <button
                    key={item.id}
                    type="button"
                    title={sidebarCollapsed ? item.label : undefined}
                    onClick={() => handleNavigate(item.id)}
                    className={`relative flex items-center text-xs font-medium transition ${
                      sidebarCollapsed
                        ? "w-full justify-between px-3 py-2.5 rounded-xl lg:w-10 lg:h-10 lg:mx-auto lg:p-0 lg:justify-center"
                        : "w-full justify-between gap-2.5 px-3 py-2.5 rounded-xl"
                    } ${
                      active
                        ? "bg-[#0A4F55] text-white shadow-sm"
                        : "text-[#0F292E]/75 hover:bg-[#0A4F55]/8 hover:text-[#0A4F55]"
                    }`}
                  >
                    <span className="flex items-center gap-2.5 min-w-0">
                      <span className="shrink-0">{item.icon}</span>
                      <span className={`truncate ${sidebarCollapsed ? "lg:hidden" : ""}`}>
                        {item.label}
                      </span>
                    </span>
                    {item.id === "alerts" && openAlerts > 0 && (
                      <span
                        className={`px-1.5 py-0.5 rounded-full text-[10px] font-semibold tabular-nums ${
                          sidebarCollapsed
                            ? "lg:absolute lg:top-1.5 lg:right-1.5 lg:w-2 lg:h-2 lg:p-0 lg:text-[0px] lg:bg-red-500 lg:ring-2 lg:ring-white"
                            : ""
                        } ${active ? "bg-white/20 text-white" : "bg-red-500/15 text-red-700"}`}
                      >
                        {openAlerts}
                      </span>
                    )}
                  </button>
                );
              })}
            </nav>
          </div>

          <div
            className={`glass-panel-subtle p-3 text-[11px] text-[#0F292E]/65 space-y-1 ${
              sidebarCollapsed ? "lg:hidden" : ""
            }`}
          >
            <p className="font-semibold text-[#0A4F55]">FININTEL AML Core</p>
            <p>Quantum Simulator: {performance?.quantum_status || "ready"}</p>
            <p className="text-[10px] opacity-80">Classical + Qiskit Aer + NetworkX</p>
          </div>
        </div>
      </aside>

      {/* Main Content Area (Container Scrolling) */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col p-3 sm:p-4 lg:pl-0 gap-3 sm:gap-4">
        {/* Top Frosted Header Bar (Pinned) */}
        <header className="glass-panel shrink-0 px-4 sm:px-5 py-3 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden p-2 rounded-xl bg-white/70 border border-[#0A4F55]/15 hover:bg-[#0A4F55]/10 shrink-0"
              aria-label="Open navigation menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={toggleSidebarCollapsed}
              title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
              className="hidden lg:inline-flex p-2 rounded-xl bg-white/60 border border-[#0A4F55]/12 text-[#0A4F55] hover:bg-white transition shrink-0"
            >
              {sidebarCollapsed ? (
                <PanelLeftOpen className="w-4 h-4" />
              ) : (
                <PanelLeftClose className="w-4 h-4" />
              )}
            </button>
            <div className="min-w-0">
              <h1 className="text-sm sm:text-base font-bold text-[#0F292E] tracking-tight truncate">
                {activeNav?.label}
              </h1>
              <p className="hidden sm:block text-[11px] text-[#0F292E]/55 truncate">
                Quantum Financial Fraud &amp; Anti-Money Laundering Intelligence
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs shrink-0">
            <span className="glass-pill px-2.5 sm:px-3 py-1.5 inline-flex items-center gap-1.5 text-[#0F292E]/75">
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  health?.database_connected ? "bg-emerald-500" : "bg-amber-500"
                }`}
              />
              <span className="hidden sm:inline">
                {health?.database_connected ? `API Online · ${health.database_backend}` : "Connecting..."}
              </span>
              <span className="sm:hidden">
                {health?.database_connected ? "Online" : "..."}
              </span>
            </span>
            <button
              type="button"
              onClick={refreshAll}
              className="glass-pill px-2.5 sm:px-3 py-1.5 inline-flex items-center gap-1.5 text-[#0A4F55] font-medium hover:bg-white transition"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Sync</span>
            </button>
          </div>
        </header>

        {/* Action Feedback Banner */}
        {banner && (
          <div
            className={`shrink-0 px-4 py-2.5 rounded-xl text-xs font-medium border ${
              banner.type === "ok"
                ? "bg-emerald-500/10 text-emerald-800 border-emerald-500/25"
                : "bg-red-500/10 text-red-800 border-red-500/25"
            }`}
          >
            {banner.text}
          </div>
        )}

        {/* Active Page Scroll Container */}
        <main
          ref={mainScrollRef}
          className={`flex-1 min-h-0 overflow-y-auto overflow-x-hidden pr-1 pb-2 ${
            compactMode ? "text-[13px]" : ""
          }`}
        >
          {activeTab === "overview" && (
            <OverviewPage
              datasetSummary={datasetSummary}
              detectionSummary={detectionSummary}
              recentAlerts={recentAlerts}
              rawFiles={rawFiles}
              busyAction={busyAction}
              onQuickLoadRaw={(fname) => handleLoadRaw(fname, 1500)}
              onRunDetection={handleRunDetection}
              onNavigate={handleNavigate}
            />
          )}
          {activeTab === "transactions" && (
            <TransactionsPage
              availableTypes={transactionTypes}
              onInspectAccount={(acctId) => handleNavigate("accounts", { accountId: acctId })}
            />
          )}
          {activeTab === "network" && (
            <NetworkPage
              onInvestigateAccount={(acctId) => handleNavigate("accounts", { accountId: acctId })}
            />
          )}
          {activeTab === "alerts" && (
            <AlertsPage
              onInvestigateAccount={(acctId) => handleNavigate("accounts", { accountId: acctId })}
              onAlertsChanged={refreshAll}
            />
          )}
          {activeTab === "accounts" && (
            <AccountInvestigationPage initialAccountId={investigatedAccountId} />
          )}
          {activeTab === "quantum" && (
            <QuantumAnalysisPage
              performance={performance}
              busyAction={busyAction}
              onTrainQuantum={() => handleTrainQuantum()}
            />
          )}
          {activeTab === "comparison" && <ModelComparisonPage performance={performance} />}
          {activeTab === "reports" && (
            <ReportsPage
              detectionSummary={detectionSummary}
              alerts={recentAlerts}
              performance={performance}
            />
          )}
          {activeTab === "settings" && (
            <SettingsPage
              health={health}
              datasetSummary={datasetSummary}
              rawFiles={rawFiles}
              thresholds={thresholds}
              busyAction={busyAction}
              onSaveThresholds={handleSaveThresholds}
              onUploadCsv={handleUploadCsv}
              onLoadRawSlice={handleLoadRaw}
              onTrainClassical={handleTrainClassical}
              onTrainQuantum={handleTrainQuantum}
              compactMode={compactMode}
              onToggleCompactMode={(next) => {
                setCompactMode(next);
                window.localStorage.setItem("finintel_compact", String(next));
              }}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
