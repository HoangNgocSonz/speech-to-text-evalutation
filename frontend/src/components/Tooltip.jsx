import React from "react";
import * as Tooltip from "@radix-ui/react-tooltip";

/**
 * Radix tooltip wrapper (Portal-based so it won't be clipped by overflow containers).
 *
 * Usage:
 *   <Tip label="..."><span className="tipTrigger">Label</span></Tip>
 */
export default function Tip({ label, children, side = "top" }) {
  return (
    <Tooltip.Root delayDuration={0}>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content className="rtTooltip" side={side} sideOffset={6}>
          <div>{label}</div>
          <Tooltip.Arrow className="rtTooltipArrow" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}
