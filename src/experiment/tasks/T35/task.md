# Clear an auction with bilateral routing costs

Select a clearing price, then allocate all executed units using a canonical integer transportation plan with conflicting priorities.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"crossing-flow/1","result":...}`. Inputs satisfy the stated constraints.

## Input and return value

The input has a positive integer `reference`, ordered lists `buys` and `sells` of 1 to 3 orders each, and `fees`, an integer matrix indexed by buy row then sell column with entries from 0 to 9. Each order contains string `owner`, positive integer limit `price`, and integer `qty` from 1 to 3. Multiple orders can share an owner. Input order determines indices.

Consider all distinct order prices, even if no units can trade. At price p, eligible buys have limit at least p and eligible sells have limit at most p. D and S are the sums of eligible quantities on each side. Choose the price maximizing volume min(D,S), then minimizing absolute imbalance |D-S|, then minimizing the distance to reference, then taking the lower price.

## Allocation priorities

Return an object with integer `price`, integer `volume` and `matrix`, a list of rows of nonnegative integer quantities. Use the same dimensions as fees. Cell [i][j] records units transferred from sell j to buy i. Each row and column sum is capped by the corresponding order quantity and must be zero for an ineligible order. The matrix sum must equal the chosen volume. Every eligible pair is allowed.

Among feasible matrices apply these priorities in order.

1. Minimize the total units between orders with identical owner strings.
2. Minimize the sum over cells of x*x + fees[i][j]*x, where x is that cell's quantity.
3. Choose the lexicographically smallest flattened matrix in row-major order.

Fill every matrix cell, including zeros. Quantity can be split among counterparties.

## Worked examples

### Example 1

Input to `solve`

```json
{"reference": 10, "buys": [{"owner": "a", "price": 9, "qty": 2}, {"owner": "b", "price": 9, "qty": 2}], "sells": [{"owner": "a", "price": 9, "qty": 2}, {"owner": "b", "price": 9, "qty": 2}], "fees": [[0, 9], [9, 0]]}
```

Returned value

```json
{"schema": "crossing-flow/1", "result": {"price": 9, "volume": 4, "matrix": [[0, 2], [2, 0]]}}
```

Crossing between different owners takes priority over the fee.

### Example 2

Input to `solve`

```json
{"reference": 10, "buys": [{"owner": "a", "price": 9, "qty": 2}, {"owner": "b", "price": 9, "qty": 2}], "sells": [{"owner": "x", "price": 9, "qty": 2}, {"owner": "x", "price": 9, "qty": 2}], "fees": [[0, 0], [0, 0]]}
```

Returned value

```json
{"schema": "crossing-flow/1", "result": {"price": 9, "volume": 4, "matrix": [[1, 1], [1, 1]]}}
```

Splitting all four cells equally minimizes the sum of squares.

Return only one <code>...</code> block containing the complete solve(case) implementation. Nothing may appear before or after the block.
