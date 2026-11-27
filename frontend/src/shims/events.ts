type Listener = (...args: unknown[]) => void;

export class EventEmitter {
  private _events: Map<string | symbol, Listener[]> = new Map();
  private _maxListeners = 10;

  setMaxListeners(n: number): this {
    this._maxListeners = n;
    return this;
  }

  getMaxListeners(): number {
    return this._maxListeners;
  }

  on(event: string | symbol, listener: Listener): this {
    const arr = this._events.get(event) ?? [];
    arr.push(listener);
    this._events.set(event, arr);
    return this;
  }

  addListener(event: string | symbol, listener: Listener): this {
    return this.on(event, listener);
  }

  once(event: string | symbol, listener: Listener): this {
    const wrapper: Listener = (...args: unknown[]) => {
      this.off(event, wrapper);
      listener(...args);
    };
    return this.on(event, wrapper);
  }

  off(event: string | symbol, listener: Listener): this {
    const arr = this._events.get(event);
    if (!arr) return this;
    const next = arr.filter((fn) => fn !== listener);
    if (next.length === 0) this._events.delete(event);
    else this._events.set(event, next);
    return this;
  }

  removeListener(event: string | symbol, listener: Listener): this {
    return this.off(event, listener);
  }

  removeAllListeners(event?: string | symbol): this {
    if (event === undefined) this._events.clear();
    else this._events.delete(event);
    return this;
  }

  emit(event: string | symbol, ...args: unknown[]): boolean {
    const arr = this._events.get(event);
    if (!arr || arr.length === 0) return false;
    for (const fn of [...arr]) {
      fn(...args);
    }
    return true;
  }

  listeners(event: string | symbol): Listener[] {
    return [...(this._events.get(event) ?? [])];
  }

  listenerCount(event: string | symbol): number {
    return (this._events.get(event) ?? []).length;
  }
}

export default EventEmitter;
