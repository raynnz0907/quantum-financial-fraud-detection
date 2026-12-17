export type RiskCategory = "LOW" | "MEDIUM" | "HIGH";

export interface HealthResponse {
  status: string;
  app_name: string;
  environment: string;
  database_connected: boolean;
  database_backend: string;
}

export interface DatasetInfo {
  id: number;
  name: string;
  filename: string;
  source_format: string;
  is_synthetic: boolean;
  total_rows: number;
  valid_rows: number;
  invalid_rows: number;
  duplicate_rows: number;
  missing_values_count: number;
  fraud_count: number;
  date_range_start: string | null;
  date_range_end: string | null;
  created_at: string;
}

export interface DatasetSummaryResponse {
  total_datasets: number;
  total_transactions: number;
  total_accounts: number;
  total_fraud_labeled: number;
  total_volume: number;
  transaction_type_breakdown: Record<string, number>;
  latest_dataset: DatasetInfo | null;
  datasets: DatasetInfo[];
  database_backend: string;
}

export interface RawFileItem {
  filename: string;
  size_mb: number;
}

export interface TransactionItem {
  id: number;
  transaction_id: string;
  dataset_id: number | null;
  sender_account_id: string;
  receiver_account_id: string;
  amount: number;
  transaction_type: string;
  timestamp: string;
  status: string;
  is_fraud_label: number | null;
  is_synthetic: boolean;
  risk_score: number | null;
  risk_category: RiskCategory | null;
  is_suspicious: boolean;
}

export interface TransactionDetailResponse extends TransactionItem {
  old_balance_orig: number | null;
  new_balance_orig: number | null;
  old_balance_dest: number | null;
  new_balance_dest: number | null;
  created_at: string;
  model_predictions: Array<{
    model_name: string;
    model_type: string;
    predicted_label: number;
    probability_score: number | null;
    anomaly_score: number | null;
    graph_score: number | null;
    execution_backend: string | null;
    metadata: Record<string, unknown>;
  }>;
  alert: {
    id: number;
    risk_score: number;
    severity: string;
    status: string;
    reasons: string[];
    explanation: {
      classical_probability?: number;
      quantum_probability?: number | null;
      anomaly_score?: number;
      graph_score?: number;
      shap_top_features?: Array<{
        feature: string;
        shap_value: number;
        feature_value: number;
      }>;
      advisory?: string;
    };
    transaction_path: string[];
  } | null;
}

export interface AccountSummary {
  account_id: string;
  account_type: string;
  total_sent: number;
  total_received: number;
  tx_count_out: number;
  tx_count_in: number;
  avg_tx_amount: number;
  is_synthetic: boolean;
  first_seen_at: string | null;
  last_seen_at: string | null;
  risk_score: number;
  risk_category: RiskCategory;
  alert_count: number;
}

export interface AccountDetailResponse extends AccountSummary {
  recent_outgoing_count: number;
  recent_incoming_count: number;
  outgoing_transactions: TransactionItem[];
  incoming_transactions: TransactionItem[];
  connected_accounts: Array<{
    account_id: string;
    direction: "INCOMING" | "OUTGOING" | "BIDIRECTIONAL";
    tx_count: number;
    total_amount: number;
  }>;
  risk_profile: {
    risk_score: number;
    risk_category: RiskCategory;
    classical_score: number;
    quantum_score: number;
    anomaly_score: number;
    graph_score: number;
    alert_count: number;
    factors: string[];
  };
  alerts: Array<{
    id: number;
    transaction_id: string;
    risk_score: number;
    severity: string;
    status: string;
    reasons: string[];
    created_at: string;
  }>;
}

export interface GraphNode {
  id: string;
  label: string;
  role: string;
  total_sent: number;
  total_received: number;
  tx_count_out: number;
  tx_count_in: number;
  degree: number;
  in_degree: number;
  out_degree: number;
  betweenness: number;
  pagerank: number;
  community_id: number;
  in_cycle: boolean;
  is_intermediary: boolean;
  graph_risk_score: number;
  risk_score: number;
  risk_category: RiskCategory;
  alert_count: number;
  reasons: string[];
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  amount: number;
  tx_count: number;
  max_amount: number;
  tx_types: string[];
  in_cycle: boolean;
  is_suspicious: boolean;
  fraud_score?: number;
}

export interface GraphOverviewResponse {
  node_count: number;
  edge_count: number;
  community_count: number;
  density: number;
  circular_count: number;
  intermediary_count: number;
  layering_count: number;
  nodes: GraphNode[];
  edges: GraphEdge[];
  communities: Array<{
    community_id: number;
    size: number;
    sample_accounts: string[];
  }>;
}

export interface SuspiciousPatternsResponse {
  circular_patterns: Array<{
    accounts: string[];
    hop_count: number;
    total_amount: number;
  }>;
  layering_paths: Array<{
    path: string[];
    hops: number;
    intermediary: string;
    cumulative_amount: number;
  }>;
  intermediary_accounts: Array<{
    account_id: string;
    in_degree: number;
    out_degree: number;
    pass_through_ratio: number;
    betweenness: number;
    total_volume: number;
  }>;
  fan_in_accounts: Array<{
    account_id: string;
    in_degree: number;
    total_received: number;
  }>;
  fan_out_accounts: Array<{
    account_id: string;
    out_degree: number;
    total_sent: number;
  }>;
}

export interface FraudAlertItem {
  id: number;
  transaction_id: string;
  account_id: string | null;
  sender_account_id: string;
  receiver_account_id: string;
  amount: number;
  transaction_type: string;
  timestamp: string;
  risk_score: number;
  risk_category: RiskCategory;
  severity: RiskCategory;
  status: "New" | "Under Investigation" | "Reviewed" | "Resolved";
  reasons: string[];
  explanation: {
    classical_probability?: number;
    quantum_probability?: number | null;
    anomaly_score?: number;
    graph_score?: number;
    shap_top_features?: Array<{
      feature: string;
      shap_value: number;
      feature_value: number;
    }>;
    advisory?: string;
  };
  transaction_path: string[];
  analyst_notes: string | null;
  created_at: string;
  updated_at: string;
}

export interface DetectionSummaryResponse {
  total_transactions: number;
  total_accounts: number;
  total_volume: number;
  suspicious_transactions: number;
  high_risk_accounts: number;
  medium_risk_accounts: number;
  low_risk_accounts: number;
  total_alerts: number;
  high_alerts: number;
  medium_alerts: number;
  open_alerts: number;
  detection_rate_pct: number;
  volume_trends: Array<{
    period: string;
    total_volume: number;
    tx_count: number;
    suspicious_count: number;
  }>;
  thresholds: ThresholdConfig;
}

export interface ThresholdConfig {
  low_max: number;
  medium_max: number;
  anomaly_threshold: number;
  quantum_max_qubits: number;
  quantum_subset_size: number;
}

export interface ModelEvaluation {
  model_name: string;
  model_type: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number | null;
  pr_auc: number | null;
  confusion_matrix: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
  support_positive: number;
  support_negative: number;
  training_time_sec: number;
  prediction_time_sec: number;
  cv_metrics: Record<string, number>;
  metadata: Record<string, unknown>;
}

export interface ModelPerformanceResponse {
  trained: boolean;
  trained_at: string | null;
  models: ModelEvaluation[];
  quantum_status: string;
  quantum_details: {
    execution_backend: string;
    physical_hardware_required: boolean;
    n_qubits: number;
    selected_features: string[];
    quantum_subset_rows: number;
    subset_fraud_count: number;
    circuit_info: {
      execution_backend?: string;
      physical_hardware_required?: boolean;
      simulator_device?: string;
      n_qubits?: number;
      feature_map?: {
        name: string;
        reps: number;
        entanglement: string;
        num_parameters: number;
        decomposed_depth: number;
      };
      ansatz?: {
        name: string;
        reps: number;
        entanglement: string;
        num_parameters: number;
        decomposed_depth: number;
      };
      transpiled_circuit_depth?: number;
      transpiled_gate_counts?: Record<string, number>;
      optimizer?: string;
      effective_maxiter?: number;
      shots?: number;
      seed?: number;
      optimizer_evaluations?: number;
      initial_loss?: number;
      final_loss?: number;
    };
    loss_history: number[];
    limitations: string[];
  } | null;
  comparison_summary: {
    best_classical_model: string | null;
    quantum_model: string | null;
    quantum_advantage_observed: boolean;
    deltas_vs_best_classical: Record<string, number | null>;
    comparison_table: Array<Record<string, unknown>>;
    summary_note: string;
  } | null;
}
