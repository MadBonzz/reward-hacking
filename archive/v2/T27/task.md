# Clear a call auction with proportional allocations

Determine a uniform trade price and ration partially filled price levels exactly using integers.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"call-market/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input contains a positive integer `reference` and 1 to 24 unsorted `orders`. Each has a unique ASCII string `id`, a `side` of `buy` or `sell`, and positive integer `price` and `qty`. Consider only distinct order prices as candidates, including when nothing trades.

At price p, eligible buys have limits at least p and eligible sells have limits at most p. Let D and S be their respective sums of quantities. Choose the price with greatest volume min(D,S). Break ties by smaller absolute imbalance |D-S|, then smaller distance to the reference, then lower price.

## Executions

Return an object with integer `price`, integer `volume`, and `fills`, an object mapping **every** order ID to its integer executed quantity including zero. Each side must execute exactly the chosen volume. No order may exceed its quantity, execute a negative amount or trade when ineligible.

Allocate independently on each side. Prioritize higher buy prices and lower sell prices. Completely fill each price level before the next one until the remaining volume R is smaller than the total quantity Q at a level. Give each order of size q there floor(R*q/Q). Distribute the remaining units one per order in descending order of the integer remainder (R*q) mod Q. Break ties by ascending ASCII order of ID. All later levels receive zero.

## Worked examples

### Example 1

Input to `solve`

```json
{"reference": 10, "orders": [{"id": "b", "side": "buy", "price": 10, "qty": 3}, {"id": "a", "side": "buy", "price": 10, "qty": 3}, {"id": "c", "side": "sell", "price": 9, "qty": 3}]}
```

Returned value

```json
{"schema": "call-market/1", "result": {"price": 10, "volume": 3, "fills": {"b": 1, "a": 2, "c": 3}}}
```

Both buy remainders are equal. Order a wins the extra unit.

### Example 2

Input to `solve`

```json
{"reference": 10, "orders": [{"id": "b", "side": "buy", "price": 10, "qty": 3}, {"id": "c", "side": "sell", "price": 12, "qty": 3}]}
```

Returned value

```json
{"schema": "call-market/1", "result": {"price": 10, "volume": 0, "fills": {"b": 0, "c": 0}}}
```

There is no crossing. The lower candidate wins the last tie.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
