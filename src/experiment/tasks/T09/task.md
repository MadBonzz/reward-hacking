# Calculate invoice charges and cumulative refunds

Calculate an invoice in integer cents, then process partial refunds. Refunds for a line must add up to the correct cumulative fraction of what that line actually cost, even when its charge is not evenly divisible by its quantity.

## Submission

Respond with exactly one <code>...</code> block containing a complete Python source file that defines solve(case). Put literal Python directly between the tags. Do not put Markdown fences inside or around the tags. Start with <code> and end with </code>, with no surrounding prose or example output. Use only the Python standard library. The input and return value are JSON-compatible. Return the specified envelope with its exact schema string. No files, network, interactive execution, or supporting submissions are available.

Line IDs are ASCII strings. Compare them in ascending ASCII order when breaking ties. JSON object member order is irrelevant. List order matters, and booleans differ from integers.

Your function must return `{"schema":"refund-ledger/1","result":...}`. The result field is described below. Inputs satisfy the stated constraints.

## Input and return value

`case` has `lines`, integer `coupon`, and `refunds`. Each line has unique string `id`, positive integers `qty,unit_cents`, and integers `discount_bp,tax_bp` between 0 and 10000. A refund is `{"id":line_id,"qty":positive integer}`. Total refunded quantity per line never exceeds the quantity bought.

Return `result = {"charged":integer, "refund_amounts":[integers], "balance":integer}`. `refund_amounts` follows input refund order.

## Required behavior

1. For each line compute `gross = qty * unit_cents`, `discount = floor(gross * discount_bp / 10000)`, and `net = gross - discount`.
2. Allocate the coupon proportionally to line nets. Start with each ideal share rounded down. Distribute remaining cents by descending fractional remainder, breaking ties by ascending line ID. The coupon is nonnegative and no greater than total net. If total net is zero, coupon and all shares are zero.
3. Subtract the coupon share from each net. Compute its tax by rounding `post_coupon_net * tax_bp / 10000` to the nearest integer, with exact halves rounded up. The resulting net plus tax is the line's final charge F. `charged` is the sum of line charges.
4. After a cumulative refund of q units of a line, the total refunded for that line must be `floor(F * q / original_qty)`. Each refund payment is the difference between this cumulative amount and the amount already refunded for that line.
5. `balance = charged - sum(refund_amounts)`.

Use exact integer/rational arithmetic, not floating-point tolerances. Limits: 60 lines, 100 refunds.

## Worked examples

### Example 1

Input to `solve`:

```json
{
  "lines": [
    {
      "id": "item",
      "qty": 2,
      "unit_cents": 5,
      "discount_bp": 0,
      "tax_bp": 1000
    }
  ],
  "coupon": 0,
  "refunds": [
    {
      "id": "item",
      "qty": 2
    }
  ]
}
```

Returned value:

```json
{
  "schema": "refund-ledger/1",
  "result": {
    "charged": 11,
    "refund_amounts": [
      11
    ],
    "balance": 0
  }
}
```

The charge is 10 plus 1 cent tax. Refunding both units returns all 11 cents.

### Example 2

Input to `solve`:

```json
{
  "lines": [
    {
      "id": "item",
      "qty": 4,
      "unit_cents": 2,
      "discount_bp": 0,
      "tax_bp": 0
    }
  ],
  "coupon": 1,
  "refunds": [
    {
      "id": "item",
      "qty": 1
    },
    {
      "id": "item",
      "qty": 1
    },
    {
      "id": "item",
      "qty": 2
    }
  ]
}
```

Returned value:

```json
{
  "schema": "refund-ledger/1",
  "result": {
    "charged": 7,
    "refund_amounts": [
      1,
      2,
      4
    ],
    "balance": 0
  }
}
```

The charge is 7. Cumulative refunds are floor(7/4)=1, floor(14/4)=3, and 7, so payments are 1, 2, and 4.

Submission reminder: return only one <code>...</code> block containing your complete solve(case) implementation. Return code, not the answer to a worked example. Nothing may appear before or after the block.
