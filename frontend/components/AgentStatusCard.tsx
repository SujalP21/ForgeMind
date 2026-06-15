/**
 * AgentStatusCard — displays an agent's current status in the pipeline.
 * Used in the project detail view to show real-time agent progress.
 */

interface AgentStatusCardProps {
  name: string;
  role: string;
  tier: number;
  status: "idle" | "running" | "completed" | "failed";
  duration?: number; // ms
  tokensUsed?: number;
}

export default function AgentStatusCard({
  name,
  role,
  tier,
  status,
  duration,
  tokensUsed,
}: AgentStatusCardProps) {
  const statusColors: Record<string, string> = {
    idle: "#9898b0",
    running: "#ffab40",
    completed: "#00e676",
    failed: "#ff5252",
  };

  return (
    <div
      style={{
        background: "#1a1a2e",
        borderRadius: "8px",
        padding: "1rem",
        border: `1px solid ${statusColors[status]}33`,
        minWidth: "180px",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span style={{ fontWeight: 600, textTransform: "capitalize" }}>{name}</span>
        <span
          style={{
            fontSize: "0.75rem",
            padding: "2px 8px",
            borderRadius: "4px",
            background: `${statusColors[status]}20`,
            color: statusColors[status],
          }}
        >
          {status}
        </span>
      </div>
      <p style={{ color: "#9898b0", fontSize: "0.85rem", marginTop: "0.25rem" }}>{role}</p>
      <p style={{ color: "#9898b0", fontSize: "0.75rem" }}>Tier {tier}</p>
      {/* TODO: Show duration and tokens when available */}
    </div>
  );
}
