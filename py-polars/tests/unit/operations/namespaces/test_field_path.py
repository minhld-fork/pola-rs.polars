from __future__ import annotations

import pytest

import polars as pl
from polars.exceptions import (
    ColumnNotFoundError,
    ComputeError,
    InvalidOperationError,
    ShapeError,
    StructFieldNotFoundError,
)
from polars.testing import assert_frame_equal


@pytest.fixture
def df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [1, 2],
            "a": [
                {"b": {"c": 1, "d": "x"}, "l": [10, 20, 30], "s": [{"f": 1}, {"f": 2}]},
                {"b": {"c": 2, "d": "y"}, "l": [40, 50], "s": [{"f": 3}]},
            ],
        }
    )


def select(df: pl.DataFrame, *exprs: pl.Expr, lazy: bool) -> pl.DataFrame:
    if lazy:
        return df.lazy().select(*exprs).collect()
    return df.select(*exprs)


@pytest.mark.parametrize("lazy", [False, True])
def test_field_path_nested_struct(df: pl.DataFrame, lazy: bool) -> None:
    out = select(df, pl.field("a.b.c"), pl.field("a.b.d"), lazy=lazy)
    expected = df.select(
        pl.col("a").struct.field("b").struct.field("c"),
        pl.col("a").struct.field("b").struct.field("d"),
    )
    assert_frame_equal(out, expected)
    assert out.columns == ["c", "d"]

    # A single segment at the top level is a column.
    assert_frame_equal(select(df, pl.field("id"), lazy=lazy), df.select("id"))
    assert_frame_equal(
        select(df, pl.field("a.b"), lazy=lazy),
        df.select(pl.col("a").struct.field("b")),
    )


@pytest.mark.parametrize("lazy", [False, True])
def test_field_path_in_expressions(df: pl.DataFrame, lazy: bool) -> None:
    out = select(df, (pl.field("a.b.c") * 10).alias("x"), lazy=lazy)
    assert out.to_dict(as_series=False) == {"x": [10, 20]}

    lf = df.lazy().filter(pl.field("a.b.d") == "y").select("id")
    assert lf.collect().to_dict(as_series=False) == {"id": [2]}

    out = df.with_columns(pl.field("a.b.c"))
    assert out.columns == ["id", "a", "c"]
    assert out["c"].to_list() == [1, 2]


@pytest.mark.parametrize("lazy", [False, True])
def test_field_path_list_of_paths(df: pl.DataFrame, lazy: bool) -> None:
    out = select(df, pl.field(["a.b.c", "a.b.d", "id"]), lazy=lazy)
    assert out.to_dict(as_series=False) == {
        "c": [1, 2],
        "d": ["x", "y"],
        "id": [1, 2],
    }


@pytest.mark.parametrize("lazy", [False, True])
def test_field_path_with_fields_scope(df: pl.DataFrame, lazy: bool) -> None:
    out = select(
        df,
        pl.col("a").struct.with_fields(
            (pl.field("b.c") * 10).alias("c10"), pl.field("l[0]").alias("l0")
        ),
        lazy=lazy,
    )
    assert out.schema["a"] == pl.Struct(
        {
            "b": pl.Struct({"c": pl.Int64, "d": pl.String}),
            "l": pl.List(pl.Int64),
            "s": pl.List(pl.Struct({"f": pl.Int64})),
            "c10": pl.Int64,
            "l0": pl.Int64,
        }
    )
    assert out.select(pl.col("a").struct.field("c10", "l0")).to_dict(
        as_series=False
    ) == {"c10": [10, 20], "l0": [10, 40]}

    # The first segment is a field of the struct, not a column.
    q = df.lazy().select(pl.col("a").struct.with_fields(pl.field("id.x")))
    with pytest.raises(InvalidOperationError, match=r"field `id` of path"):
        q.collect()

    # The output name is the last field, so this replaces the top-level `c`.
    s = pl.DataFrame({"s": [{"c": 0, "b": {"c": 5}}]})
    out = s.select(pl.col("s").struct.with_fields(pl.field("b.c")))
    assert out.to_dict(as_series=False) == {"s": [{"c": 5, "b": {"c": 5}}]}


@pytest.mark.parametrize("lazy", [False, True])
def test_field_path_escaping(lazy: bool) -> None:
    df = pl.DataFrame(
        {
            "x.y": [{"z.w": 1, "`q": 2, "[0]": 3}],
        }
    )
    out = select(
        df,
        pl.field("`x.y`.`z.w`"),
        pl.field("`x.y`.```q`"),
        pl.field("`x.y`.`[0]`"),
        lazy=lazy,
    )
    assert out.to_dict(as_series=False) == {"z.w": [1], "`q": [2], "[0]": [3]}


@pytest.mark.parametrize("lazy", [False, True])
def test_field_path_literal_name_first(lazy: bool) -> None:
    # A column literally named `a.b` wins over the path `a` -> `b`.
    df = pl.DataFrame({"a": [{"b": 1}], "a.b": [2]})
    assert select(df, pl.field("a.b"), lazy=lazy).to_dict(as_series=False) == {
        "a.b": [2]
    }
    assert select(df, pl.field("`a`.b"), lazy=lazy).to_dict(as_series=False) == {
        "b": [1]
    }

    # Same for fields inside `with_fields`.
    df = pl.DataFrame({"s": [{"x.y": 1, "x": {"y": 2}}]})
    out = select(
        df,
        pl.col("s").struct.with_fields(
            pl.field("x.y").alias("lit"), pl.field("`x`.y").alias("path")
        ),
        lazy=lazy,
    )
    assert out.to_dict(as_series=False) == {
        "s": [{"x.y": 1, "x": {"y": 2}, "lit": 1, "path": 2}]
    }

    # Names that don't parse as paths still work if they exist.
    df = pl.DataFrame({"s": [{"a[": 1, "`": 2}]})
    out = select(
        df, pl.col("s").struct.with_fields(pl.field("a[") + pl.field("`")), lazy=lazy
    )
    assert out.to_dict(as_series=False) == {"s": [{"a[": 3, "`": 2}]}


@pytest.mark.parametrize("lazy", [False, True])
def test_field_path_index(df: pl.DataFrame, lazy: bool) -> None:
    out = select(
        df,
        pl.field("a.l[0]").alias("first"),
        pl.field("a.l[-1]").alias("last"),
        pl.field("a.s[0].f"),
        pl.field("a.l[1]"),
        lazy=lazy,
    )
    assert out.to_dict(as_series=False) == {
        "first": [10, 40],
        "last": [30, 50],
        "f": [1, 3],
        # The output name of a trailing index is that of the last field.
        "l": [20, 50],
    }
    assert_frame_equal(
        out.select("f"),
        df.select(pl.col("a").struct.field("s").list.get(0).struct.field("f")),
    )

    with pytest.raises(ComputeError, match="out of bounds"):
        select(df, pl.field("a.l[2]"), lazy=lazy)
    with pytest.raises(ComputeError, match="out of bounds"):
        select(df, pl.field("a.l[-3]"), lazy=lazy)


@pytest.mark.parametrize("lazy", [False, True])
def test_field_path_index_array(lazy: bool) -> None:
    df = pl.DataFrame(
        {"a": [[{"x": 1}, {"x": 2}], [{"x": 3}, {"x": 4}]]},
        schema={"a": pl.Array(pl.Struct({"x": pl.Int64}), 2)},
    )
    out = select(df, pl.field("a[1].x"), pl.field("a[-2]"), lazy=lazy)
    assert out.to_dict(as_series=False) == {"x": [2, 4], "a": [{"x": 1}, {"x": 3}]}

    out = select(df, pl.field("a[].x"), lazy=lazy)
    assert out.to_dict(as_series=False) == {"x": [1, 2, 3, 4]}

    with pytest.raises(ComputeError, match="out of bounds"):
        select(df, pl.field("a[2]"), lazy=lazy)


@pytest.mark.parametrize("lazy", [False, True])
def test_field_path_explode(df: pl.DataFrame, lazy: bool) -> None:
    out = select(df, pl.field("a.s[].f"), lazy=lazy)
    assert out.to_dict(as_series=False) == {"f": [1, 2, 3]}
    assert_frame_equal(
        out,
        df.select(pl.col("a").struct.field("s").list.explode().struct.field("f")),
    )

    out = select(df, pl.field("a.l[]"), lazy=lazy)
    assert out.to_dict(as_series=False) == {"l": [10, 20, 30, 40, 50]}

    with pytest.raises(ShapeError):
        df.with_columns(pl.field("a.l[]"))
    with pytest.raises(ShapeError):
        df.lazy().with_columns(pl.field("a.l[]")).collect()

    with pytest.raises(
        InvalidOperationError, match="not allowed with non-length preserving"
    ):
        select(df, pl.col("a").struct.with_fields(pl.field("l[]")), lazy=lazy)


def test_field_path_map_not_supported(df: pl.DataFrame) -> None:
    with pytest.raises(InvalidOperationError, match=r"`\[\*\]`.*not supported yet"):
        df.select(pl.field("a.s[*].f"))
    with pytest.raises(InvalidOperationError, match=r"cannot be applied to struct"):
        df.select(pl.field("a.b[*]"))
    with pytest.raises(InvalidOperationError, match=r"not supported yet"):
        df.lazy().select(pl.col("a").struct.with_fields(pl.field("l[*]"))).collect()


@pytest.mark.parametrize(
    ("path", "msg"),
    [
        ("a..b", r"expected a field name, found `\.` \(at index 2\)"),
        ("a.", r"found end of path \(at index 2\)"),
        ("a.b[x]", r"expected an integer.*found `x` \(at index 4\)"),
        ("a.b[0", r"unclosed `\[` \(at index 3\)"),
        ("a]", r"found `\]` \(at index 1\)"),
        ("`a", r"unterminated backtick-quoted name \(at index 0\)"),
    ],
)
def test_field_path_parse_errors(df: pl.DataFrame, path: str, msg: str) -> None:
    with pytest.raises(InvalidOperationError, match=msg):
        df.select(pl.field(path))
    with pytest.raises(InvalidOperationError, match=r"invalid field path"):
        df.lazy().select(pl.field(path)).collect()


def test_field_path_missing(df: pl.DataFrame) -> None:
    with pytest.raises(
        StructFieldNotFoundError,
        match=r'field "z" not found in struct at "a\.b".*available fields: \["c", "d"\]',
    ):
        df.select(pl.field("a.b.z"))
    with pytest.raises(
        StructFieldNotFoundError, match=r'field "z" not found in struct at "a\.s\[0\]"'
    ):
        df.select(pl.field("a.s[0].z"))
    with pytest.raises(ColumnNotFoundError, match=r'"nope"'):
        df.select(pl.field("nope.b"))
    with pytest.raises(ColumnNotFoundError, match=r'"nope"'):
        df.lazy().select(pl.field("nope")).collect()
    with pytest.raises(
        InvalidOperationError, match=r'cannot index into dtype i64 at "a\.b\.c"'
    ):
        df.select(pl.field("a.b.c[0]"))
    with pytest.raises(
        InvalidOperationError, match=r'cannot select field "x" of dtype i64 at "id"'
    ):
        df.select(pl.field("id.x"))
    with pytest.raises(StructFieldNotFoundError, match=r"`\.\*` is not supported"):
        df.select(pl.field("a.*"))

    # Inside `with_fields`, a missing plain field keeps its error.
    with pytest.raises(InvalidOperationError, match=r"field `z` does not exist"):
        df.select(pl.col("a").struct.with_fields(pl.field("z")))


def test_field_path_schema(df: pl.DataFrame) -> None:
    lf = df.lazy().select(pl.field("a.b.c"), pl.field("a.s[].f"), pl.field("a.l[0]"))
    assert lf.collect_schema() == pl.Schema(
        {"c": pl.Int64, "f": pl.Int64, "l": pl.Int64}
    )


def test_field_path_arg_sort_by(df: pl.DataFrame) -> None:
    out = df.select(pl.arg_sort_by(pl.field("a.b.c"), descending=True))
    assert out.to_dict(as_series=False) == {"c": [1, 0]}

    # Inside `with_fields` too (this used to panic).
    s = pl.DataFrame({"s": [{"x": 2}, {"x": 1}]})
    out = s.select(
        pl.col("s").struct.with_fields(pl.arg_sort_by(pl.field("x")).alias("i"))
    )
    assert out.to_dict(as_series=False) == {"s": [{"x": 2, "i": 1}, {"x": 1, "i": 0}]}


@pytest.mark.parametrize("lazy", [False, True])
def test_field_path_group_by_head_tail(lazy: bool) -> None:
    df = pl.DataFrame(
        {"id": [1, 2, 3], "a": [{"b": {"c": 1}}, {"b": {"c": 2}}, {"b": {"c": 2}}]}
    )
    gb = (df.lazy() if lazy else df).group_by(pl.field("a.b.c"), maintain_order=True)
    head = gb.head(1)
    tail = gb.tail(1)
    if isinstance(head, pl.LazyFrame):
        head = head.collect()
    if isinstance(tail, pl.LazyFrame):
        tail = tail.collect()
    assert head.select("c", "id").to_dict(as_series=False) == {
        "c": [1, 2],
        "id": [1, 2],
    }
    assert tail.select("c", "id").to_dict(as_series=False) == {
        "c": [1, 2],
        "id": [1, 3],
    }


def test_field_path_meta() -> None:
    assert pl.field("a.b.c").meta.root_names() == ["a"]
    assert pl.field("a.b.c").meta.output_name() == "c"
    assert pl.field("a.l[0][]").meta.output_name() == "l"
    assert pl.field("a[0]").meta.output_name() == "a"
    assert pl.field("`x.y`.z").meta.root_names() == ["x.y"]
    assert (pl.field("a.b") + pl.col("x")).meta.root_names() == ["a", "x"]
    # A name that doesn't parse as a path is taken as is.
    assert pl.field("a[b").meta.output_name() == "a[b"
    assert pl.field(["a.b", "c"]).meta.output_name(raise_if_undetermined=False) is None

    # Inside `with_fields`, `pl.field` names a struct field, not a column.
    e = pl.col("s").struct.with_fields(pl.field("x.y") + pl.col("z"))
    assert e.meta.root_names() == ["s", "z"]
    assert e.meta.output_name() == "s"

    df1 = pl.DataFrame({"a": [{"b": 2}, {"b": 1}], "v": [1, 2]})
    df2 = pl.DataFrame({"a": [{"b": 1}], "w": [3]})
    # `align_frames` aligns on the output name of the key, which must be a column; a
    # path now fails the same way as the hand-written expression.
    for on in [pl.field("a.b"), pl.col("a").struct.field("b")]:
        with pytest.raises(ColumnNotFoundError, match='"b"'):
            pl.align_frames(df1, df2, on=on)


def test_field_path_in_list_eval() -> None:
    df = pl.DataFrame(
        {"l": [[{"x": {"y": 1}}, {"x": {"y": 2}}]], "x": [{"y": 5}], "n": [5]}
    )
    for e in [
        pl.field("n"),
        pl.field("x.y"),
        pl.element().struct.field("x").struct.field("y") + pl.field("n"),
        pl.field("__PL_ELEMENT"),
    ]:
        with pytest.raises(
            InvalidOperationError, match=r"not allowed in `eval`.*pl\.element\(\)"
        ):
            df.lazy().select(pl.col("l").list.eval(e)).collect_schema()

    # Inside `with_fields` within `eval`, `pl.field` names a field of the element.
    out = df.select(
        pl.col("l").list.eval(
            pl.element().struct.with_fields(pl.field("x.y").alias("z"))
        )
    )
    assert out.to_dict(as_series=False) == {
        "l": [[{"x": {"y": 1}, "z": 1}, {"x": {"y": 2}, "z": 2}]]
    }
