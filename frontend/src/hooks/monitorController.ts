export interface FrameGate {
  dispatch<T>(task: () => Promise<T>, onSuccess: (value: T) => void): Promise<boolean>;
  invalidate(): void;
  isBusy(): boolean;
  currentEpoch(): number;
}

/**
 * Enforces single-flight frame inference and drops late responses after stop/invalidation.
 */
export function createFrameGate(): FrameGate {
  let inFlight = false;
  let epoch = 0;

  return {
    async dispatch<T>(
      task: () => Promise<T>,
      onSuccess: (value: T) => void,
    ): Promise<boolean> {
      if (inFlight) {
        return false;
      }
      inFlight = true;
      const ticket = epoch;
      try {
        const result = await task();
        if (ticket === epoch) {
          onSuccess(result);
          return true;
        }
        return false;
      } finally {
        if (ticket === epoch) {
          inFlight = false;
        }
      }
    },

    invalidate(): void {
      epoch += 1;
      inFlight = false;
    },

    isBusy(): boolean {
      return inFlight;
    },

    currentEpoch(): number {
      return epoch;
    },
  };
}
