import React from "react";

interface QuantumCircuitDiagramProps {
  nQubits: number;
  selectedFeatures: string[];
  featureMapReps: number;
  ansatzReps: number;
  entanglement: string;
}

export const QuantumCircuitDiagram: React.FC<QuantumCircuitDiagramProps> = ({
  nQubits,
  selectedFeatures,
  featureMapReps,
  ansatzReps,
  entanglement,
}) => {
  const qubits = Math.max(2, Math.min(12, nQubits || 8));
  const rowHeight = 46;
  const topPad = 36;
  const height = topPad + qubits * rowHeight + 24;
  const width = 820;

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full min-w-[660px] h-auto select-none"
        aria-label="Variational Quantum Classifier Circuit Schematic"
      >
        {/* Stage group headers */}
        <text x="155" y="18" fontSize="10.5" fontWeight="600" fill="#0A4F55" textAnchor="middle">
          1. Initialisation &amp; Angle Encoding
        </text>
        <text x="395" y="18" fontSize="10.5" fontWeight="600" fill="#0A4F55" textAnchor="middle">
          2. ZZFeatureMap ({featureMapReps}x · {entanglement})
        </text>
        <text x="615" y="18" fontSize="10.5" fontWeight="600" fill="#0A4F55" textAnchor="middle">
          3. RealAmplitudes Ansatz ({ansatzReps}x)
        </text>
        <text x="760" y="18" fontSize="10.5" fontWeight="600" fill="#0A4F55" textAnchor="middle">
          4. Measure
        </text>

        {/* Stage divider backdrops */}
        <rect x="265" y="26" width="250" height={height - 38} rx="10" fill="#0A4F55" fillOpacity="0.04" stroke="#0A4F55" strokeOpacity="0.12" strokeDasharray="4 3" />
        <rect x="528" y="26" width="175" height={height - 38} rx="10" fill="#88AEB3" fillOpacity="0.08" stroke="#0A4F55" strokeOpacity="0.12" strokeDasharray="4 3" />

        {Array.from({ length: qubits }).map((_, q) => {
          const y = topPad + q * rowHeight + 16;
          const feat = selectedFeatures[q] || `x[${q}]`;
          const shortFeat = feat.length > 16 ? `${feat.slice(0, 15)}…` : feat;

          return (
            <g key={q}>
              {/* Qubit wire */}
              <line x1="115" y1={y} x2="780" y2={y} stroke="#0F292E" strokeOpacity="0.28" strokeWidth="1.5" />

              {/* Qubit label & feature mapping */}
              <text x="12" y={y - 3} fontSize="11" fontWeight="700" fill="#0A4F55">
                q[{q}] |0⟩
              </text>
              <text x="12" y={y + 11} fontSize="9.5" fill="#0F292E" fillOpacity="0.6">
                {shortFeat}
              </text>

              {/* Hadamard Gate */}
              <rect x="130" y={y - 13} width="26" height="26" rx="6" fill="#0A4F55" />
              <text x="143" y={y + 4} textAnchor="middle" fontSize="11" fontWeight="700" fill="#FFFFFF">
                H
              </text>

              {/* Angle rotation gate */}
              <rect x="172" y={y - 13} width="64" height="26" rx="6" fill="#FFFFFF" stroke="#0A4F55" strokeWidth="1.4" />
              <text x="204" y={y + 4} textAnchor="middle" fontSize="10" fontWeight="600" fill="#0A4F55">
                P(2·x[{q}])
              </text>

              {/* Linear CX entanglement links in ZZFeatureMap */}
              {q < qubits - 1 && (
                <g>
                  <line
                    x1={310 + q * 36}
                    y1={y}
                    x2={310 + q * 36}
                    y2={y + rowHeight}
                    stroke="#0A4F55"
                    strokeWidth="1.6"
                  />
                  <circle cx={310 + q * 36} cy={y} r="4.5" fill="#0A4F55" />
                  <circle
                    cx={310 + q * 36}
                    cy={y + rowHeight}
                    r="8"
                    fill="#FFFFFF"
                    stroke="#0A4F55"
                    strokeWidth="1.6"
                  />
                  <line
                    x1={310 + q * 36 - 5}
                    y1={y + rowHeight}
                    x2={310 + q * 36 + 5}
                    y2={y + rowHeight}
                    stroke="#0A4F55"
                    strokeWidth="1.4"
                  />
                  <line
                    x1={310 + q * 36}
                    y1={y + rowHeight - 5}
                    x2={310 + q * 36}
                    y2={y + rowHeight + 5}
                    stroke="#0A4F55"
                    strokeWidth="1.4"
                  />
                </g>
              )}

              {/* ZZ Phase rotation block */}
              <rect x="444" y={y - 13} width="54" height="26" rx="6" fill="#E7F0F2" stroke="#0A4F55" strokeOpacity="0.45" />
              <text x="471" y={y + 4} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="#0A4F55">
                ZZ(φ)
              </text>

              {/* Variational Ry(theta) */}
              <rect x="546" y={y - 13} width="56" height="26" rx="6" fill="#0A4F55" fillOpacity="0.88" />
              <text x="574" y={y + 4} textAnchor="middle" fontSize="10" fontWeight="600" fill="#FFFFFF">
                Ry(θ{q})
              </text>

              {/* Ansatz entanglement */}
              {q < qubits - 1 && (
                <g>
                  <line
                    x1={624 + q * 16}
                    y1={y}
                    x2={624 + q * 16}
                    y2={y + rowHeight}
                    stroke="#5D878C"
                    strokeWidth="1.5"
                  />
                  <circle cx={624 + q * 16} cy={y} r="4" fill="#5D878C" />
                  <circle
                    cx={624 + q * 16}
                    cy={y + rowHeight}
                    r="7"
                    fill="#FFFFFF"
                    stroke="#5D878C"
                    strokeWidth="1.5"
                  />
                </g>
              )}

              {/* Measurement gate */}
              <rect x="742" y={y - 13} width="32" height="26" rx="6" fill="#0F292E" />
              <path
                d={`M ${749} ${y + 5} A 9 9 0 0 1 ${767} ${y + 5}`}
                fill="none"
                stroke="#FFFFFF"
                strokeWidth="1.4"
              />
              <line x1="758" y1={y + 5} x2="765" y2={y - 6} stroke="#88AEB3" strokeWidth="1.5" />
            </g>
          );
        })}
      </svg>
    </div>
  );
};
