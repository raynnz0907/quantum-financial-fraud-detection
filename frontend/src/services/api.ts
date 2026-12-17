import type {
  AccountDetailResponse,
  AccountSummary,
  DatasetSummaryResponse,
  DetectionSummaryResponse,
  FraudAlertItem,
  GraphOverviewResponse,
  HealthResponse,
  ModelPerformanceResponse,
  RawFileItem,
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

export const api = {
  getHealth: () => apiRequest<HealthResponse>("/health"),

  getDatasetSummary: () => apiRequest<DatasetSummaryResponse>("/api/dataset/summary"),

  getRawFiles: () => apiRequest<{ files: RawFileItem[] }>("/api/dataset/raw-files"),

  loadRawDataset: (payload: {
    filename: string;
    max_rows: number;
    dataset_name?: string;
    is_synthetic?: boolean;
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

  getAccountNetwork: (accountId: string, hops = 2) =>
    apiRequest<{
      account_id: string;
      found: boolean;
      nodes: GraphOverviewResponse["nodes"];
      edges: GraphOverviewResponse["edges"];
      account_reasons?: string[];
      account_graph_score?: number;
    }>(`/api/accounts/${encodeURIComponent(accountId)}/network?hops=${hops}`),

  getGraphOverview: (maxNodes = 90) =>
    apiRequest<GraphOverviewResponse>(`/api/graph/overview?max_nodes=${maxNodes}`),

  getSuspiciousPatterns: () =>
    apiRequest<SuspiciousPatternsResponse>("/api/graph/suspicious-patterns"),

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

  getModelPerformance: () => apiRequest<ModelPerformanceResponse>("/api/models/performance"),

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
      body: JSON.stringify(payload),
    }),
};
