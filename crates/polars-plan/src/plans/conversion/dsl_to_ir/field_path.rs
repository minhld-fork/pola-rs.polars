//! Path strings for `pl.field`, e.g. `pl.field("a.b[0].c")`.
//!
//! A path is desugared into the existing struct / list / array expressions, so it gets no
//! dedicated IR node or kernel.
//!
//! ```text
//! path     := segment ( step )*
//! step     := "." segment          # struct field
//!           | "[" int "]"          # list/array element by index (negative allowed)
//!           | "[]"                 # explode
//!           | "[*]"                # map over elements (reserved, not supported yet)
//! segment  := ident | "`" escaped "`"
//! ident    := any chars except . [ ] `
//! escaped  := any chars, with `` for a literal backtick
//! ```
use std::fmt::Write;

use polars_core::chunked_array::ops::ExplodeOptions;

use super::*;
use crate::constants::get_pl_element_name;
use crate::dsl::functions::lit;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum PathStep {
    Field(PlSmallStr),
    Index(i64),
    Explode,
    /// `[*]`, parsed but not yet supported.
    MapElements,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FieldPath {
    pub root: PlSmallStr,
    pub steps: Vec<PathStep>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PathParseError {
    /// Character index into the path at which the error occurred.
    pub pos: usize,
    pub msg: String,
}

fn is_special(c: char) -> bool {
    matches!(c, '.' | '[' | ']' | '`')
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn err<T>(&self, pos: usize, msg: impl Into<String>) -> Result<T, PathParseError> {
        Err(PathParseError {
            pos,
            msg: msg.into(),
        })
    }

    fn segment(&mut self) -> Result<PlSmallStr, PathParseError> {
        match self.peek() {
            None => self.err(self.pos, "expected a field name, found end of path"),
            Some('`') => {
                let start = self.pos;
                self.pos += 1;
                let mut name = String::new();
                loop {
                    match self.peek() {
                        None => return self.err(start, "unterminated backtick-quoted name"),
                        Some('`') if self.chars.get(self.pos + 1) == Some(&'`') => {
                            name.push('`');
                            self.pos += 2;
                        },
                        Some('`') => {
                            self.pos += 1;
                            return Ok(name.into());
                        },
                        Some(c) => {
                            name.push(c);
                            self.pos += 1;
                        },
                    }
                }
            },
            Some(c) if is_special(c) => {
                self.err(self.pos, format!("expected a field name, found `{c}`"))
            },
            Some(_) => {
                let start = self.pos;
                while self.peek().is_some_and(|c| !is_special(c)) {
                    self.pos += 1;
                }
                Ok(self.chars[start..self.pos]
                    .iter()
                    .collect::<String>()
                    .into())
            },
        }
    }

    fn bracket(&mut self) -> Result<PathStep, PathParseError> {
        let start = self.pos;
        self.pos += 1;
        let content_start = self.pos;
        while self.peek().is_some_and(|c| c != ']') {
            self.pos += 1;
        }
        if self.peek().is_none() {
            return self.err(start, "unclosed `[`");
        }
        let content: String = self.chars[content_start..self.pos].iter().collect();
        self.pos += 1;

        match content.as_str() {
            "" => Ok(PathStep::Explode),
            "*" => Ok(PathStep::MapElements),
            s => {
                let digits = s.strip_prefix('-').unwrap_or(s);
                if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
                    return self.err(
                        content_start,
                        format!("expected an integer, `*` or nothing inside `[...]`, found `{s}`"),
                    );
                }
                match s.parse::<i64>() {
                    Ok(i) => Ok(PathStep::Index(i)),
                    Err(_) => self.err(content_start, format!("index `{s}` is out of range")),
                }
            },
        }
    }
}

pub(super) fn parse_field_path(path: &str) -> Result<FieldPath, PathParseError> {
    let mut p = Parser {
        chars: path.chars().collect(),
        pos: 0,
    };
    let root = p.segment()?;
    let mut steps = Vec::new();
    while let Some(c) = p.peek() {
        match c {
            '.' => {
                p.pos += 1;
                steps.push(PathStep::Field(p.segment()?));
            },
            '[' => steps.push(p.bracket()?),
            '`' => return p.err(p.pos, "expected `.`, `[` or end of path, found `` ` ``"),
            c => {
                return p.err(
                    p.pos,
                    format!("expected `.`, `[` or end of path, found `{c}`"),
                );
            },
        }
    }
    Ok(FieldPath { root, steps })
}

fn write_segment(out: &mut String, name: &str) {
    if !name.is_empty() && !name.chars().any(is_special) {
        out.push_str(name);
    } else {
        out.push('`');
        out.push_str(&name.replace('`', "``"));
        out.push('`');
    }
}

fn write_step(out: &mut String, step: &PathStep) {
    match step {
        PathStep::Field(name) => {
            out.push('.');
            write_segment(out, name);
        },
        PathStep::Index(i) => write!(out, "[{i}]").unwrap(),
        PathStep::Explode => out.push_str("[]"),
        PathStep::MapElements => out.push_str("[*]"),
    }
}

/// The output name and root of `pl.field(name)` without a schema: `name` read as a path, or
/// taken whole if it doesn't parse. With a schema an exact column or field name wins instead, so
/// this can differ for a column literally named like a path (e.g. `a.b`).
pub(crate) fn field_path_names(name: &PlSmallStr) -> (PlSmallStr, PlSmallStr) {
    match parse_field_path(name) {
        Ok(FieldPath { root, steps }) => {
            let output_name = steps
                .iter()
                .rev()
                .find_map(|s| match s {
                    PathStep::Field(f) => Some(f.clone()),
                    _ => None,
                })
                .unwrap_or_else(|| root.clone());
            (output_name, root)
        },
        Err(_) => (name.clone(), name.clone()),
    }
}

/// Resolve the `pl.field(path)` that is not an exact field name of the `with_fields` scope into
/// an expression made of existing expressions.
///
/// At the top level the root is a column of the input schema, inside `struct.with_fields` it is
/// a field of the struct in scope. An exact column name is used as is (`a.b` may be a column).
pub(super) fn field_path_to_expr(path: &PlSmallStr, ctx: &ExprToIRContext) -> PolarsResult<Expr> {
    // Inside `list.eval` / `arr.eval` the schema still holds the outer columns, but those can't
    // be used there.
    polars_ensure!(
        ctx.with_fields.is_some() || !ctx.schema.contains(&get_pl_element_name()),
        InvalidOperation:
        "`pl.field({path:?})` is not allowed in `eval` outside of `struct.with_fields`; use `pl.element()` to refer to the element, e.g. `pl.element().struct.field(...)`"
    );
    if ctx.with_fields.is_none() && ctx.schema.contains(path) {
        return Ok(Expr::Column(path.clone()));
    }

    let what = if ctx.with_fields.is_some() {
        "field"
    } else {
        "column"
    };
    let FieldPath { root, steps } = parse_field_path(path).map_err(|e| {
        polars_err!(
            InvalidOperation:
            "invalid field path {path:?}: {} (at index {}), and no {what} with that exact name exists",
            e.msg, e.pos
        )
    })?;

    let (mut expr, mut dtype) = match &ctx.with_fields {
        Some(with_fields) => {
            let Some(dtype) = with_fields.get(&root) else {
                let fields = with_fields.iter_names_cloned().collect::<Vec<_>>();
                if steps.is_empty() {
                    polars_bail!(
                        InvalidOperation: "field `{root}` does not exist on struct with fields {:?}",
                        fields.as_slice()
                    );
                }
                polars_bail!(
                    InvalidOperation:
                    "field `{root}` of path {path:?} does not exist on struct with fields {:?}",
                    fields.as_slice()
                );
            };
            (Expr::Field([root.clone()].into()), dtype.clone())
        },
        None => {
            let dtype = match ctx.schema.get(&root) {
                Some(dtype) => dtype.clone(),
                None if ctx.check_column_names => {
                    return Err(ctx
                        .schema
                        .column_not_found_err(&root)
                        .wrap_msg(|m| format!("{m}\n\n(resolving field path {path:?})")));
                },
                None => DataType::Unknown(Default::default()),
            };
            (Expr::Column(root.clone()), dtype)
        },
    };

    // Rendered path up to the current step, for errors.
    let mut at = String::new();
    write_segment(&mut at, &root);

    for step in steps {
        let explode_options = ExplodeOptions {
            empty_as_null: false,
            keep_nulls: true,
        };
        (expr, dtype) = match (&step, dtype) {
            (PathStep::Field(name), DataType::Struct(fields)) => {
                let Some(field) = fields.iter().find(|f| f.name() == name) else {
                    let hint = if name == "*" {
                        "; selecting all fields with `.*` is not supported yet"
                    } else {
                        ""
                    };
                    polars_bail!(
                        StructFieldNotFound:
                        "field {name:?} not found in struct at {at:?} of path {path:?}; available fields: {:?}{hint}",
                        fields.iter().map(|f| f.name().as_str()).collect::<Vec<_>>()
                    );
                };
                let dtype = field.dtype().clone();
                let expr = expr.map_unary(FunctionExpr::StructExpr(StructFunction::FieldByName(
                    name.clone(),
                )));
                (expr, dtype)
            },
            (PathStep::Index(i), DataType::List(inner)) => {
                (expr.list().get(lit(*i), false), *inner)
            },
            #[cfg(feature = "dtype-array")]
            (PathStep::Index(i), DataType::Array(inner, _)) => {
                (expr.arr().get(lit(*i), false), *inner)
            },
            (PathStep::Explode, DataType::List(inner)) => (expr.explode(explode_options), *inner),
            #[cfg(feature = "dtype-array")]
            (PathStep::Explode, DataType::Array(inner, _)) => {
                (expr.arr().explode(explode_options), *inner)
            },
            (PathStep::MapElements, DataType::Struct(_)) => polars_bail!(
                InvalidOperation:
                "`[*]` cannot be applied to struct at {at:?} of path {path:?}; use `.name` to select a field (selecting all fields with `.*` is not supported yet)"
            ),
            (PathStep::MapElements, _) => polars_bail!(
                InvalidOperation:
                "`[*]` in field path {path:?} is not supported yet; use `.list.eval(pl.element()...)` or `.arr.eval(pl.element()...)` to map over the elements at {at:?}"
            ),
            // The schema is not known (e.g. in schema-less `meta` methods): assume structs and
            // lists.
            (PathStep::Field(name), dtype @ DataType::Unknown(_)) => (
                expr.map_unary(FunctionExpr::StructExpr(StructFunction::FieldByName(
                    name.clone(),
                ))),
                dtype,
            ),
            (PathStep::Index(i), dtype @ DataType::Unknown(_)) => {
                (expr.list().get(lit(*i), false), dtype)
            },
            (PathStep::Explode, dtype @ DataType::Unknown(_)) => {
                (expr.explode(explode_options), dtype)
            },
            (PathStep::Field(name), dtype) => polars_bail!(
                InvalidOperation:
                "cannot select field {name:?} of dtype {dtype} at {at:?} of path {path:?}; expected a struct"
            ),
            (PathStep::Index(_) | PathStep::Explode, dtype) => polars_bail!(
                InvalidOperation:
                "cannot index into dtype {dtype} at {at:?} of path {path:?}; expected a list or array"
            ),
        };
        write_step(&mut at, &step);
    }

    Ok(expr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> FieldPath {
        parse_field_path(s).unwrap()
    }

    fn parse_err(s: &str) -> PathParseError {
        parse_field_path(s).unwrap_err()
    }

    fn field(s: &str) -> PathStep {
        PathStep::Field(s.into())
    }

    #[test]
    fn test_parse_field_path() {
        assert_eq!(
            parse("a"),
            FieldPath {
                root: "a".into(),
                steps: vec![]
            }
        );
        assert_eq!(parse("a.b.c").steps, vec![field("b"), field("c")]);
        assert_eq!(
            parse("a[0][-1][].b[*]").steps,
            vec![
                PathStep::Index(0),
                PathStep::Index(-1),
                PathStep::Explode,
                field("b"),
                PathStep::MapElements
            ]
        );
        assert_eq!(parse("my col.x y").root, "my col");
        assert_eq!(parse("my col.x y").steps, vec![field("x y")]);
        assert_eq!(parse("ä.ö").steps, vec![field("ö")]);
    }

    #[test]
    fn test_parse_field_path_escaped() {
        let p = parse("`x.y`.`[0]`.``");
        assert_eq!(p.root, "x.y");
        assert_eq!(p.steps, vec![field("[0]"), field("")]);
        assert_eq!(parse("`a``b`").root, "a`b");
        assert_eq!(parse("````").root, "`");
        assert_eq!(
            parse("a.`b`[1]").steps,
            vec![field("b"), PathStep::Index(1)]
        );
    }

    #[test]
    fn test_parse_field_path_errors() {
        let cases: &[(&str, usize, &str)] = &[
            ("", 0, "expected a field name, found end of path"),
            ("a.", 2, "expected a field name, found end of path"),
            ("a..b", 2, "expected a field name, found `.`"),
            (".a", 0, "expected a field name, found `.`"),
            ("[0]", 0, "expected a field name, found `[`"),
            ("a.[0]", 2, "expected a field name, found `[`"),
            ("a[0", 1, "unclosed `[`"),
            (
                "a[x]",
                2,
                "expected an integer, `*` or nothing inside `[...]`, found `x`",
            ),
            (
                "a[-]",
                2,
                "expected an integer, `*` or nothing inside `[...]`, found `-`",
            ),
            (
                "a[1.5]",
                2,
                "expected an integer, `*` or nothing inside `[...]`, found `1.5`",
            ),
            (
                "a[+1]",
                2,
                "expected an integer, `*` or nothing inside `[...]`, found `+1`",
            ),
            (
                "a[ 1]",
                2,
                "expected an integer, `*` or nothing inside `[...]`, found ` 1`",
            ),
            (
                "a[99999999999999999999]",
                2,
                "index `99999999999999999999` is out of range",
            ),
            ("a]", 1, "expected `.`, `[` or end of path, found `]`"),
            ("a[0]b", 4, "expected `.`, `[` or end of path, found `b`"),
            ("a`b`", 1, "expected `.`, `[` or end of path, found `` ` ``"),
            ("`a`b", 3, "expected `.`, `[` or end of path, found `b`"),
            ("`ab", 0, "unterminated backtick-quoted name"),
            ("a.`b``", 2, "unterminated backtick-quoted name"),
            ("ä.", 2, "expected a field name, found end of path"),
        ];
        for (path, pos, msg) in cases {
            let e = parse_err(path);
            assert_eq!(
                (e.pos, e.msg.as_str()),
                (*pos, *msg),
                "unexpected error for {path:?}"
            );
        }
    }

    #[test]
    fn test_field_path_names() {
        let names = |s: &str| {
            let (out, root) = field_path_names(&s.into());
            (out.to_string(), root.to_string())
        };
        assert_eq!(names("a.b.c"), ("c".into(), "a".into()));
        assert_eq!(names("a.l[0][]"), ("l".into(), "a".into()));
        assert_eq!(names("a[0]"), ("a".into(), "a".into()));
        assert_eq!(names("`x.y`"), ("x.y".into(), "x.y".into()));
        assert_eq!(names("a[b"), ("a[b".into(), "a[b".into()));
    }

    #[test]
    fn test_write_path_roundtrip() {
        for path in ["a.b[0][]", "`x.y`.z", "`a``b`[-3]", "a.``", "a[*]"] {
            let p = parse(path);
            let mut out = String::new();
            write_segment(&mut out, &p.root);
            for step in &p.steps {
                write_step(&mut out, step);
            }
            assert_eq!(out, path);
        }
    }
}
