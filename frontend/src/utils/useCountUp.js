import { useEffect, useRef, useState } from "react";

export function useCountUp(target, duration = 460) {
  const numericTarget = Number(target) || 0;
  const [display, setDisplay] = useState(numericTarget);
  const prevRef = useRef(numericTarget);

  useEffect(() => {
    const startVal = prevRef.current;
    if (startVal === numericTarget) {
      setDisplay(numericTarget);
      return undefined;
    }
    let rafId = 0;
    const startTime = performance.now();
    const step = (now) => {
      const t = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const next = Math.round(startVal + (numericTarget - startVal) * eased);
      setDisplay(next);
      if (t < 1) {
        rafId = requestAnimationFrame(step);
      } else {
        prevRef.current = numericTarget;
      }
    };
    rafId = requestAnimationFrame(step);
    return () => {
      cancelAnimationFrame(rafId);
      prevRef.current = numericTarget;
    };
  }, [numericTarget, duration]);

  return display;
}
