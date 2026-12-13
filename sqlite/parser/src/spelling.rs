use turso_ast::{
    fmt::{ToSqlContext, WriteSql},
    Cmd,
};

use crate::{lexer::Lexer, parser::Parser, token::TokenType};

struct PreserveSpelling;

impl ToSqlContext for PreserveSpelling {
    // Bare markers renumber by position on reparse; the reparse-and-compare
    // gate rejects any command whose print order differs from slot order.
    fn number_anonymous_parameters(&self) -> bool {
        false
    }

    fn implicit_spelling(&self) -> Option<fn(&str, &str) -> Option<String>> {
        Some(restore_whitespace)
    }

    fn bare_fallback_keywords(&self) -> bool {
        true
    }
}

struct Lexeme<'a> {
    whitespace: &'a str,
    kind: TokenType,
    text: &'a str,
}

// Comments are not whitespace: a trailing line comment could swallow
// syntax emitted by the enclosing formatter.
fn next_lexeme<'a>(input: &'a str, lexer: &mut Lexer<'a>) -> Option<Option<Lexeme<'a>>> {
    let begin = lexer.offset;
    loop {
        let start = lexer.offset;
        let Some(token) = lexer.next().transpose().ok()? else {
            return Some(None);
        };
        let text = input.get(start..lexer.offset)?;
        if token.token_type != TokenType::TK_NONE {
            return Some(Some(Lexeme {
                whitespace: input.get(begin..start)?,
                kind: token.token_type,
                text,
            }));
        }
        if !text.bytes().all(|byte| byte.is_ascii_whitespace()) {
            return None;
        }
    }
}

fn restore_whitespace(rendered: &str, source: &str) -> Option<String> {
    let mut output = String::with_capacity(source.len());
    let mut source_lexer = Lexer::new(source.as_bytes());
    let mut rendered_lexer = Lexer::new(rendered.as_bytes());
    loop {
        match (
            next_lexeme(rendered, &mut rendered_lexer)?,
            next_lexeme(source, &mut source_lexer)?,
        ) {
            (Some(a), Some(b)) if a.kind == b.kind && a.text == b.text => {
                output.push_str(b.whitespace);
                output.push_str(a.text);
            }
            (None, None) => return Some(output),
            _ => return None,
        }
    }
}

/// Render an unmodified SQLite command while preserving the spelling SQLite
/// derives result labels from.
///
/// Retained spelling contributes only whitespace around unchanged tokens.
/// Return None when the rendered command does not reparse to the input AST.
/// Ordinary display is unaffected; for a rewrite, use it and assign
/// intentional aliases explicitly.
pub fn render_with_implicit_spelling(command: &Cmd) -> Option<String> {
    let sql = command.displayer(&PreserveSpelling).to_string();
    let mut parser = Parser::new(sql.as_bytes());
    if parser.next_cmd().ok()?.as_ref() == Some(command) && parser.next_cmd().ok()?.is_none() {
        Some(sql)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use turso_ast::{As, Expr, Literal, Name, OneSelect, ResultColumn, Stmt};

    fn parse(sql: &str) -> Cmd {
        let mut parser = Parser::new(sql.as_bytes());
        let cmd = parser.next_cmd().unwrap().unwrap();
        assert!(parser.next_cmd().unwrap().is_none());
        cmd
    }

    #[test]
    fn fallback_keywords_are_bare_only_when_checked() {
        let cmd = parse(
            r#"SELECT action, "action", replace(s,'a','b') FROM t WHERE key = 1 AND replace(*) = 0"#,
        );
        assert_eq!(
            cmd.to_string(),
            r#"SELECT "action", "action", "replace" (s, 'a', 'b') FROM t WHERE "key" = 1 AND "replace" (*) = 0;"#
        );
        let checked = render_with_implicit_spelling(&cmd).unwrap();
        assert_eq!(
            checked,
            r#"SELECT action, "action", replace(s,'a','b') FROM t WHERE key = 1 AND replace (*) = 0;"#
        );
        assert_eq!(parse(&checked), cmd);
    }

    #[test]
    fn markers_are_bare_only_when_checked() {
        let cmd = parse("SELECT ?, ?5, ?, :p, ?, :p, ?1 UNION ALL SELECT ?, ?12, ?, :p");
        assert_eq!(
            cmd.to_string(),
            "SELECT ?1, ?5, ?6, :p, ?8, :p, ?1 UNION ALL SELECT ?9, ?12, ?13, :p;"
        );
        let checked = render_with_implicit_spelling(&cmd).unwrap();
        assert_eq!(
            checked,
            "SELECT ?, ?5, ?, :p, ?, :p, ?1 UNION ALL SELECT ?, ?12, ?, :p;"
        );
        assert_eq!(parse(&checked), cmd);
    }

    #[test]
    fn checked_markers_reject_reordered_slots() {
        // The AST keeps `LIMIT a, b` as limit b, offset a, and prints it as
        // `LIMIT b OFFSET a`, which reverses the anonymous slot order.
        let cmd = parse("SELECT 1 LIMIT ?, ?");
        assert_eq!(cmd.to_string(), "SELECT 1 LIMIT ?2 OFFSET ?1;");
        assert!(render_with_implicit_spelling(&cmd).is_none());

        let exact = parse("SELECT 1 LIMIT ?2 OFFSET ?1");
        assert_eq!(exact.to_string(), "SELECT 1 LIMIT ?2 OFFSET ?1;");
        assert_eq!(
            render_with_implicit_spelling(&exact).as_deref(),
            Some("SELECT 1 LIMIT ?2 OFFSET ?1;")
        );
    }

    #[test]
    fn preserves_labels_without_turning_them_into_aliases() {
        for sql in [
            "SELECT CASE WHEN 1 THEN  2 ELSE 3 END",
            r#"SELECT "1  +  2" FROM (SELECT 1  +  2)"#,
            "CREATE VIEW v AS SELECT 1  +  2",
            "CREATE TABLE t AS SELECT 1  +  2",
            "CREATE TRIGGER tr AFTER INSERT ON t BEGIN SELECT RAISE(ABORT, 'no'); END",
        ] {
            let cmd = parse(sql);
            let rendered = render_with_implicit_spelling(&cmd).unwrap();
            assert_eq!(parse(&rendered), cmd);
        }
    }

    #[test]
    fn rejects_stale_or_forged_label_text() {
        let mut cmd = parse("SELECT 1  +  2");
        assert_eq!(cmd.to_string(), "SELECT 1 + 2;");
        assert!(render_with_implicit_spelling(&cmd)
            .unwrap()
            .contains("1  +  2"));
        let Cmd::Stmt(Stmt::Select(select)) = &mut cmd else {
            panic!()
        };
        let OneSelect::Select { columns, .. } = &mut select.body.select else {
            panic!()
        };
        let ResultColumn::Expr(expr, _) = &mut columns[0] else {
            panic!()
        };
        *expr = Box::new(Expr::Literal(Literal::Numeric("8".into())));
        assert_eq!(cmd.to_string(), "SELECT 8;");
        assert!(render_with_implicit_spelling(&cmd).is_none());

        let mut cmd = parse("SELECT 8, 9");
        let Cmd::Stmt(Stmt::Select(select)) = &mut cmd else {
            panic!()
        };
        let OneSelect::Select { columns, .. } = &mut select.body.select else {
            panic!()
        };
        let ResultColumn::Expr(_, alias) = &mut columns[0] else {
            panic!()
        };
        *alias = Some(As::ImplicitColumnName(Name::exact("8 -- note".into())));
        assert_eq!(cmd.to_string(), "SELECT 8, 9;");
        assert!(render_with_implicit_spelling(&cmd).is_none());
        assert!(restore_whitespace("1 = 2", "1 == 2").is_none());
        assert!(restore_whitespace("'a b'", "'ab'").is_none());
        assert!(restore_whitespace("8", "8; SELECT 9").is_none());
    }
}
