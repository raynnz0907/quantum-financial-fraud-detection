import type {
  AccountDetailResponse,
  AccountSummary,
  DatasetSummaryResponse,
  DetectionSummaryResponse,
  FraudAlertItem,
  GraphEdge,
  GraphNode,
  GraphOverviewResponse,
  HealthResponse,
  ModelPerformanceResponse,
  RawFileItem,
  RiskCategory,
  SuspiciousPatternsResponse,
  ThresholdConfig,
  TransactionDetailResponse,
  TransactionItem,
} from "../types/api";

const BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) || "";

async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const apiKey = window.localStorage.getItem("finintel_api_key") || "";
  const headers = new Headers(init?.headers);
  if (apiKey) {
    headers.set("X-API-Key", apiKey);
  }
  if (!(init?.body instanceof FormData) && !headers.has("Content-Type") && init?.body) {
    headers.set("Content-Type", "application/json");
  }

  const resp = await fetch(`${BASE_URL}${path}`, {
    ...init,
    headers,
  });

  if (!resp.ok) {
    let message = `Request failed (${resp.status})`;
    try {
      const err = await resp.json();
      if (err?.detail) message = String(err.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(message);
  }
  return (await resp.json()) as T;
}

function toRiskCategory(scorePct: number, isSuspicious: boolean): RiskCategory {
  if (scorePct >= 70) return "HIGH";
  if (scorePct >= 40 || isSuspicious) return "MEDIUM";
  return "LOW";
}

function adaptGraphNodes(rawNodes: Array<Record<string, unknown>>): GraphNode[] {
  return rawNodes.map((n) => {
    const indicators = Array.isArray(n.indicators) ? (n.indicators as string[]) : [];
    const graphRisk01 = Number(n.graph_risk_score ?? 0);
    const riskScore = Math.round(graphRisk01 * 100);
    const isSusp = Boolean(n.is_suspicious);
    const inDeg = Number(n.in_degree ?? 0);
    const outDeg = Number(n.out_degree ?? 0);
    const inCycle = indicators.some((msg) => msg.toLowerCase().includes("circular"));
    const isIntermediary = indicators.some(
      (msg) =>
        msg.toLowerCase().includes("pass-through") ||
        msg.toLowerCase().includes("intermediary") ||
        msg.toLowerCase().includes("layering")
    );
    return {
      id: String(n.id ?? ""),
      label: String(n.label ?? n.id ?? ""),
      role: String(n.account_type ?? "CUSTOMER"),
      total_sent: Number(n.total_sent ?? 0),
      total_received: Number(n.total_received ?? 0),
      tx_count_out: Number(n.tx_count_out ?? 0),
      tx_count_in: Number(n.tx_count_in ?? 0),
      degree: inDeg + outDeg,
      in_degree: inDeg,
      out_degree: outDeg,
      betweenness: Number(n.betweenness_centrality ?? 0),
      pagerank: Number(n.pagerank ?? 0),
      community_id: Number(n.community_id ?? 0),
      in_cycle: inCycle,
      is_intermediary: isIntermediary,
      graph_risk_score: graphRisk01,
      risk_score: riskScore,
      risk_category: toRiskCategory(riskScore, isSusp),
      alert_count: 0,
      reasons: indicators,
    };
  });
}

function adaptGraphEdges(rawEdges: Array<Record<string, unknown>>): GraphEdge[] {
  return rawEdges.map((e) => {
    const isCycle = Boolean(e.in_cycle);
    const isSusp = isCycle || Boolean(e.is_suspicious);
    const weight = Number(e.weight ?? e.amount ?? 0);
    const txCount = Number(e.tx_count ?? 1);
    return {
      id: String(e.id ?? `${e.source}->${e.target}`),
      source: String(e.source ?? ""),
      target: String(e.target ?? ""),
      amount: weight,
      tx_count: txCount,
      max_amount: Number(e.avg_amount ?? weight),
      tx_types: Array.isArray(e.transaction_types) ? (e.transaction_types as string[]) : [],
      in_cycle: isCycle,
      is_suspicious: isSusp,
      fraud_score: isCycle ? 88 : isSusp ? 78 : 15,
    };
  });
}

function adaptModelPerformance(raw: Record<string, unknown>): ModelPerformanceResponse {
  const models = Array.isArray(raw.models) ? (raw.models as ModelPerformanceResponse["models"]) : [];
  const rawQ = (raw.quantum_details as Record<string, unknown> | null) || null;
  const rawComp = (raw.comparison_summary as Record<string, unknown> | null) || null;

  let quantumDetails: ModelPerformanceResponse["quantum_details"] = null;
  if (rawQ) {
    const arch = (rawQ.architecture as Record<string, unknown> | undefined) || {};
    const trainSub = (rawQ.train_subset_info as Record<string, unknown> | undefined) || {};
    const fm = (arch.feature_map as Record<string, unknown> | undefined) || {};
    const ans = (arch.ansatz as Record<string, unknown> | undefined) || {};
    const lossHistory = Array.isArray(rawQ.loss_history) ? (rawQ.loss_history as number[]) : [];
    const fmGates = (fm.gate_counts as Record<string, number> | undefined) || {};
    const ansGates = (ans.gate_counts as Record<string, number> | undefined) || {};
    const mergedGates: Record<string, number> = { ...fmGates };
    Object.entries(ansGates).forEach(([k, v]) => {
      mergedGates[k] = (mergedGates[k] || 0) + Number(v || 0);
    });

    quantumDetails = {
      execution_backend: String(rawQ.execution_backend || arch.execution_backend || "qiskit_aer_simulator"),
      physical_hardware_required: Boolean(rawQ.is_hardware ?? false),
      n_qubits: Number(arch.num_qubits ?? 8),
      selected_features: Array.isArray(arch.selected_features) ? (arch.selected_features as string[]) : [],
      quantum_subset_rows: Number(trainSub.subset_rows ?? 0),
      subset_fraud_count: Number(trainSub.fraud_rows ?? 0),
      circuit_info: {
        execution_backend: String(rawQ.execution_backend || "qiskit_aer_simulator"),
        physical_hardware_required: false,
        simulator_device: String(
          arch.execution_backend || "Qiskit AerSimulator + SamplerV2 (Local Classical Simulation)"
        ),
        n_qubits: Number(arch.num_qubits ?? 8),
        feature_map: {
          name: String(fm.name || "ZZFeatureMap"),
          reps: Number(fm.reps ?? 1),
          entanglement: String(fm.entanglement || "linear"),
          num_parameters: Number(fm.num_parameters ?? 8),
          decomposed_depth: Number(fm.depth ?? 0),
        },
        ansatz: {
          name: String(ans.name || "RealAmplitudes"),
          reps: Number(ans.reps ?? 2),
          entanglement: String(ans.entanglement || "linear"),
          num_parameters: Number(ans.trainable_parameters ?? 24),
          decomposed_depth: Number(ans.depth ?? 0),
        },
        transpiled_circuit_depth: Number(fm.depth ?? 0) + Number(ans.depth ?? 0),
        transpiled_gate_counts: mergedGates,
        optimizer: String(arch.optimizer || "COBYLA"),
        effective_maxiter: Number(arch.maxiter ?? 80),
        shots: arch.shots !== null && arch.shots !== undefined ? Number(arch.shots) : 1024,
        optimizer_evaluations: lossHistory.length,
        initial_loss: lossHistory.length > 0 ? lossHistory[0] : undefined,
        final_loss: lossHistory.length > 0 ? lossHistory[lossHistory.length - 1] : undefined,
      },
      loss_history: lossHistory,
      limitations: Array.isArray(rawQ.limitations) ? (rawQ.limitations as string[]) : [],
    };
  }

  let comparisonSummary: ModelPerformanceResponse["comparison_summary"] = null;
  if (rawComp && rawComp.has_classical) {
    comparisonSummary = {
      best_classical_model: (rawComp.best_classical_model as string | null) ?? null,
      quantum_model: (rawComp.quantum_model as string | null) ?? null,
      quantum_advantage_observed: Boolean(rawComp.quantum_advantage_observed ?? false),
      deltas_vs_best_classical:
        (rawComp.deltas_quantum_minus_best_classical as Record<string, number | null>) || {},
      comparison_table: [],
      summary_note: String(
        rawComp.experimental_verdict ||
          rawComp.summary_note ||
          "Classical and Qiskit Aer simulator evaluations loaded."
      ),
    };
  }

  return {
    trained: Boolean(raw.trained),
    trained_at: (raw.trained_at as string | null) ?? null,
    models,
    quantum_status: String(raw.quantum_status || "not_trained"),
    quantum_details: quantumDetails,
    comparison_summary: comparisonSummary,
  };
}

export const api = {
  getHealth: () => apiRequest<HealthResponse>("/health"),

  getDatasetSummary: () => apiRequest<DatasetSummaryResponse>("/api/dataset/summary"),

  getRawFiles: () => apiRequest<{ files: RawFileItem[] }>("/api/dataset/raw-files"),

  loadRawDataset: (payload: {
    filename: string;
    max_rows: number;
    dataset_name?: string;
    is_synthetic?: boolean;
    replace_existing?: boolean;
  }) =>
    apiRequest<{ inserted_transactions: number; accounts_upserted: number }>("/api/dataset/load-raw", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  uploadDataset: (file: File, datasetName?: string, isSynthetic = false) => {
    const form = new FormData();
    form.append("file", file);
    if (datasetName) form.append("dataset_name", datasetName);
    form.append("is_synthetic", String(isSynthetic));
    return apiRequest<{ inserted_transactions: number; accounts_upserted: number }>(
      "/api/dataset/upload",
      { method: "POST", body: form }
    );
  },

  getTransactions: (params: Record<string, string | number | undefined>) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== "ALL") qs.set(k, String(v));
    });
    return apiRequest<{ total: number; limit: number; offset: number; items: TransactionItem[] }>(
      `/api/transactions?${qs.toString()}`
    );
  },

  getTransactionDetail: (transactionId: string) =>
    apiRequest<TransactionDetailResponse>(`/api/transactions/${encodeURIComponent(transactionId)}`),

  getAccounts: (params: { limit?: number; offset?: number; search?: string; risk_category?: string }) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== "ALL") qs.set(k, String(v));
    });
    return apiRequest<{ total: number; items: AccountSummary[] }>(`/api/accounts?${qs.toString()}`);
  },

  getAccountDetail: (accountId: string) =>
    apiRequest<AccountDetailResponse>(`/api/accounts/${encodeURIComponent(accountId)}`),

  getAccountNetwork: async (accountId: string, hops = 2) => {
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/accounts/${encodeURIComponent(accountId)}/network?hops=${hops}`
    );
    const ego = (raw.ego_graph as Record<string, unknown> | undefined) || {};
    const rawNodes = Array.isArray(raw.nodes)
      ? (raw.nodes as Array<Record<string, unknown>>)
      : Array.isArray(ego.nodes)
      ? (ego.nodes as Array<Record<string, unknown>>)
      : [];
    const rawEdges = Array.isArray(raw.edges)
      ? (raw.edges as Array<Record<string, unknown>>)
      : Array.isArray(ego.edges)
      ? (ego.edges as Array<Record<string, unknown>>)
      : [];
    return {
      account_id: String(raw.account_id ?? accountId),
      found: rawNodes.length > 0,
      nodes: adaptGraphNodes(rawNodes),
      edges: adaptGraphEdges(rawEdges),
      account_reasons: Array.isArray(raw.indicators) ? (raw.indicators as string[]) : [],
      account_graph_score: Number(raw.graph_risk_score ?? 0),
    };
  },

  getGraphOverview: async (
    maxNodes = 12,
    options?: { search?: string; onlySuspicious?: boolean }
  ): Promise<GraphOverviewResponse> => {
    const qs = new URLSearchParams({ max_nodes: String(maxNodes) });
    if (options?.search && options.search.trim()) {
      qs.set("search", options.search.trim());
    }
    if (options?.onlySuspicious) {
      qs.set("only_suspicious", "true");
    }
    const raw = await apiRequest<Record<string, unknown>>(`/api/graph/overview?${qs.toString()}`);
    const graphObj = (raw.graph as Record<string, unknown> | undefined) || {};
    const rawNodes = Array.isArray(graphObj.nodes) ? (graphObj.nodes as Array<Record<string, unknown>>) : [];
    const rawEdges = Array.isArray(graphObj.edges) ? (graphObj.edges as Array<Record<string, unknown>>) : [];
    const totalNodes = Number(raw.total_nodes ?? graphObj.node_count ?? rawNodes.length);
    const totalEdges = Number(raw.total_edges ?? graphObj.edge_count ?? rawEdges.length);
    const density = totalNodes > 1 ? totalEdges / (totalNodes * (totalNodes - 1)) : 0;

    return {
      node_count: totalNodes,
      edge_count: totalEdges,
      community_count: Number(raw.community_count ?? 0),
      density: Number(density.toFixed(6)),
      circular_count: Number(raw.circular_loops_count ?? 0),
      intermediary_count: Number(raw.suspicious_intermediaries_count ?? 0),
      layering_count: Number(raw.layering_chains_count ?? 0),
      nodes: adaptGraphNodes(rawNodes),
      edges: adaptGraphEdges(rawEdges),
      communities: Array.isArray(raw.communities)
        ? (raw.communities as GraphOverviewResponse["communities"])
        : [],
    };
  },

  getSuspiciousPatterns: async (): Promise<SuspiciousPatternsResponse> => {
    const raw = await apiRequest<Record<string, unknown>>("/api/graph/suspicious-patterns");
    const circles = Array.isArray(raw.circular_transactions)
      ? (raw.circular_transactions as Array<Record<string, unknown>>)
      : [];
    const layers = Array.isArray(raw.layering_chains)
      ? (raw.layering_chains as Array<Record<string, unknown>>)
      : [];
    const interms = Array.isArray(raw.suspicious_intermediaries)
      ? (raw.suspicious_intermediaries as Array<Record<string, unknown>>)
      : [];

    return {
      circular_patterns: circles.map((c) => ({
        accounts: Array.isArray(c.path) ? (c.path as string[]) : ((c.accounts as string[]) || []),
        hop_count: Number(c.length ?? 0),
        total_amount: Number(c.total_cycled_amount ?? 0),
      })),
      layering_paths: layers.map((l) => {
        const path = Array.isArray(l.path) ? (l.path as string[]) : [];
        return {
          path,
          hops: Number(l.hops ?? Math.max(0, path.length - 1)),
          intermediary: path.length > 2 ? path[1] : path[0] || "",
          cumulative_amount: Number(l.initial_amount ?? 0),
        };
      }),
      intermediary_accounts: interms.map((h) => ({
        account_id: String(h.account_id ?? ""),
        in_degree: Number(h.in_degree ?? 0),
        out_degree: Number(h.out_degree ?? 0),
        pass_through_ratio: Number(h.pass_through_ratio ?? 0),
        betweenness: Number(h.betweenness_centrality ?? 0),
        total_volume: Number(h.in_volume ?? 0) + Number(h.out_volume ?? 0),
      })),
      fan_in_accounts: [],
      fan_out_accounts: [],
    };
  },

  runDetection: (payload?: Partial<ThresholdConfig>) =>
    apiRequest<{
      transactions_scored: number;
      alerts_generated: number;
      high_risk_transactions: number;
      medium_risk_transactions: number;
      high_risk_accounts: number;
    }>("/api/detection/run", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),

  getAlerts: (params: { status?: string; severity?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== "ALL") qs.set(k, String(v));
    });
    return apiRequest<{ total: number; items: FraudAlertItem[] }>(
      `/api/detection/alerts?${qs.toString()}`
    );
  },

  updateAlert: (alertId: number, payload: { status?: string; analyst_notes?: string }) =>
    apiRequest<FraudAlertItem>(`/api/detection/alerts/${alertId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),

  getDetectionSummary: () => apiRequest<DetectionSummaryResponse>("/api/detection/summary"),

  getDetectionConfig: () => apiRequest<ThresholdConfig>("/api/detection/config"),

  updateDetectionConfig: (payload: Partial<ThresholdConfig>) =>
    apiRequest<ThresholdConfig>("/api/detection/config", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  getAlertsCsvUrl: () => `${BASE_URL}/api/detection/export-csv`,

  getModelPerformance: async () => {
    const raw = await apiRequest<Record<string, unknown>>("/api/models/performance");
    return adaptModelPerformance(raw);
  },

  trainModels: (payload: { test_size?: number; tune_hyperparameters?: boolean; include_quantum?: boolean }) =>
    apiRequest<Record<string, unknown>>("/api/models/train", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  trainQuantumModel: (payload: {
    n_qubits?: number;
    subset_size?: number;
    maxiter?: number;
    shots?: number;
    selection_method?: "curated" | "mutual_info";
  }) =>
    apiRequest<Record<string, unknown>>("/api/models/train-quantum", {
      method: "POST",
      body: JSON.stringify({
        num_qubits: payload.n_qubits ?? 8,
        train_subset_size: payload.subset_size ?? 400,
        eval_subset_size: Math.min(300, payload.subset_size ?? 300),
        maxiter: payload.maxiter ?? 80,
        shots: payload.shots ?? 1024,
        simulation_mode: "shot_based",
        learning_rate: 0.25,
      }),
    }),
};
