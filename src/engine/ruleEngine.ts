import {
  EXTENDED_RULE_VARIABLES,
  RuleEvaluationResult,
  ToleranceRule,
} from './types';

export class RuleSecurityError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'RuleSecurityError';
  }
}

type TokenKind =
  | 'NUMBER'
  | 'IDENT'
  | 'OP'
  | 'LPAREN'
  | 'RPAREN'
  | 'COMMA'
  | 'EOF';

interface Token {
  kind: TokenKind;
  value: string;
  pos: number;
}

type AstNode =
  | { kind: 'number'; value: number }
  | { kind: 'bool'; value: boolean }
  | { kind: 'var'; name: string }
  | { kind: 'unary'; op: '+' | '-' | 'not'; operand: AstNode }
  | { kind: 'binary'; op: '+' | '-' | '*' | '/'; left: AstNode; right: AstNode }
  | { kind: 'compare'; first: AstNode; ops: CompareOp[]; comparators: AstNode[] }
  | { kind: 'boolop'; op: 'and' | 'or'; left: AstNode; right: AstNode }
  | { kind: 'call'; fnName: AllowedFnName; args: AstNode[] };

type CompareOp = '<' | '<=' | '>' | '>=' | '==' | '!=';
type AllowedFnName = 'abs' | 'min' | 'max' | 'round' | 'sqrt';

const ALLOWED_FN_ARITY: Record<AllowedFnName, { min: number; max: number }> = {
  abs: { min: 1, max: 1 },
  sqrt: { min: 1, max: 1 },
  round: { min: 1, max: 2 },
  min: { min: 1, max: 8 },
  max: { min: 1, max: 8 },
};

const COMPARE_OPS = new Set<string>(['<', '<=', '>', '>=', '==', '!=']);

function tokenize(expression: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  const len = expression.length;

  while (i < len) {
    const ch = expression[i];
    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') {
      i++;
      continue;
    }

    if (ch === '(') {
      tokens.push({ kind: 'LPAREN', value: '(', pos: i++ });
      continue;
    }
    if (ch === ')') {
      tokens.push({ kind: 'RPAREN', value: ')', pos: i++ });
      continue;
    }
    if (ch === ',') {
      tokens.push({ kind: 'COMMA', value: ',', pos: i++ });
      continue;
    }

    const twoChar = expression.slice(i, i + 2);
    if (twoChar === '<=' || twoChar === '>=' || twoChar === '==' || twoChar === '!=') {
      tokens.push({ kind: 'OP', value: twoChar, pos: i });
      i += 2;
      continue;
    }

    if (ch === '+' || ch === '-' || ch === '*' || ch === '/' || ch === '<' || ch === '>') {
      tokens.push({ kind: 'OP', value: ch, pos: i++ });
      continue;
    }

    if ((ch >= '0' && ch <= '9') || (ch === '.' && i + 1 < len && expression[i + 1] >= '0' && expression[i + 1] <= '9')) {
      const start = i;
      let sawDot = false;
      while (i < len) {
        const c = expression[i];
        if (c >= '0' && c <= '9') {
          i++;
        } else if (c === '.' && !sawDot) {
          sawDot = true;
          i++;
        } else {
          break;
        }
      }
      if (i < len && (expression[i] === 'e' || expression[i] === 'E')) {
        i++;
        if (i < len && (expression[i] === '+' || expression[i] === '-')) {
          i++;
        }
        const expStart = i;
        while (i < len && expression[i] >= '0' && expression[i] <= '9') {
          i++;
        }
        if (i === expStart) {
          throw new RuleSecurityError(`Invalid scientific notation at position ${start}`);
        }
      }
      tokens.push({ kind: 'NUMBER', value: expression.slice(start, i), pos: start });
      continue;
    }

    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch === '_') {
      const start = i;
      i++;
      while (
        i < len &&
        ((expression[i] >= 'a' && expression[i] <= 'z') ||
          (expression[i] >= 'A' && expression[i] <= 'Z') ||
          (expression[i] >= '0' && expression[i] <= '9') ||
          expression[i] === '_')
      ) {
        i++;
      }
      tokens.push({ kind: 'IDENT', value: expression.slice(start, i), pos: start });
      continue;
    }

    throw new RuleSecurityError(`Disallowed character "${ch}" at position ${i}`);
  }

  tokens.push({ kind: 'EOF', value: '', pos: len });
  return tokens;
}

class AstParser {
  private idx = 0;
  private nodeCount = 0;

  constructor(
    private readonly tokens: Token[],
    private readonly allowedVariables: ReadonlySet<string>,
    private readonly maxNodes: number,
    private readonly maxDepth: number,
  ) {}

  private peek(): Token {
    return this.tokens[this.idx];
  }

  private consume(): Token {
    const tok = this.tokens[this.idx];
    this.idx++;
    return tok;
  }

  private bumpNode(depth: number): void {
    this.nodeCount++;
    if (this.nodeCount > this.maxNodes) {
      throw new RuleSecurityError(
        `Expression exceeds maximum AST node count (${this.maxNodes})`,
      );
    }
    if (depth > this.maxDepth) {
      throw new RuleSecurityError(
        `Expression exceeds maximum AST depth (${this.maxDepth})`,
      );
    }
  }

  public parseExpression(): AstNode {
    const node = this.parseOr(0);
    if (this.peek().kind !== 'EOF') {
      throw new RuleSecurityError(
        `Unexpected trailing token "${this.peek().value}" at position ${this.peek().pos}`,
      );
    }
    return node;
  }

  private parseOr(depth: number): AstNode {
    let left = this.parseAnd(depth);
    while (this.peek().kind === 'IDENT' && this.peek().value === 'or') {
      this.consume();
      this.bumpNode(depth + 1);
      const right = this.parseAnd(depth + 1);
      left = { kind: 'boolop', op: 'or', left, right };
    }
    return left;
  }

  private parseAnd(depth: number): AstNode {
    let left = this.parseNot(depth);
    while (this.peek().kind === 'IDENT' && this.peek().value === 'and') {
      this.consume();
      this.bumpNode(depth + 1);
      const right = this.parseNot(depth + 1);
      left = { kind: 'boolop', op: 'and', left, right };
    }
    return left;
  }

  private parseNot(depth: number): AstNode {
    if (this.peek().kind === 'IDENT' && this.peek().value === 'not') {
      this.consume();
      this.bumpNode(depth + 1);
      return { kind: 'unary', op: 'not', operand: this.parseNot(depth + 1) };
    }
    return this.parseComparison(depth);
  }

  private parseComparison(depth: number): AstNode {
    const first = this.parseAdditive(depth);
    const ops: CompareOp[] = [];
    const comparators: AstNode[] = [];

    while (this.peek().kind === 'OP' && COMPARE_OPS.has(this.peek().value)) {
      const op = this.consume().value as CompareOp;
      this.bumpNode(depth + 1);
      ops.push(op);
      comparators.push(this.parseAdditive(depth + 1));
    }

    if (ops.length === 0) {
      return first;
    }
    return { kind: 'compare', first, ops, comparators };
  }

  private parseAdditive(depth: number): AstNode {
    let left = this.parseMultiplicative(depth);
    while (
      this.peek().kind === 'OP' &&
      (this.peek().value === '+' || this.peek().value === '-')
    ) {
      const op = this.consume().value as '+' | '-';
      this.bumpNode(depth + 1);
      const right = this.parseMultiplicative(depth + 1);
      left = { kind: 'binary', op, left, right };
    }
    return left;
  }

  private parseMultiplicative(depth: number): AstNode {
    let left = this.parseUnary(depth);
    while (
      this.peek().kind === 'OP' &&
      (this.peek().value === '*' || this.peek().value === '/')
    ) {
      const op = this.consume().value as '*' | '/';
      this.bumpNode(depth + 1);
      const right = this.parseUnary(depth + 1);
      left = { kind: 'binary', op, left, right };
    }
    return left;
  }

  private parseUnary(depth: number): AstNode {
    if (
      this.peek().kind === 'OP' &&
      (this.peek().value === '+' || this.peek().value === '-')
    ) {
      const op = this.consume().value as '+' | '-';
      this.bumpNode(depth + 1);
      return { kind: 'unary', op, operand: this.parseUnary(depth + 1) };
    }
    return this.parsePrimary(depth);
  }

  private parsePrimary(depth: number): AstNode {
    this.bumpNode(depth);
    const tok = this.peek();

    if (tok.kind === 'NUMBER') {
      this.consume();
      const val = Number(tok.value);
      if (!Number.isFinite(val)) {
        throw new RuleSecurityError(`Non-finite numeric constant "${tok.value}"`);
      }
      return { kind: 'number', value: val };
    }

    if (tok.kind === 'LPAREN') {
      this.consume();
      const inner = this.parseOr(depth + 1);
      if (this.peek().kind !== 'RPAREN') {
        throw new RuleSecurityError(`Missing closing parenthesis at position ${this.peek().pos}`);
      }
      this.consume();
      return inner;
    }

    if (tok.kind === 'IDENT') {
      this.consume();
      const ident = tok.value;

      if (ident.startsWith('_')) {
        throw new RuleSecurityError(`Private or dunder identifier "${ident}" is not allowed`);
      }

      if (ident === 'true' || ident === 'True') {
        return { kind: 'bool', value: true };
      }
      if (ident === 'false' || ident === 'False') {
        return { kind: 'bool', value: false };
      }

      if (this.peek().kind === 'LPAREN') {
        if (!(ident in ALLOWED_FN_ARITY)) {
          throw new RuleSecurityError(`Function "${ident}" is not whitelisted`);
        }
        const fnName = ident as AllowedFnName;
        this.consume();
        const args: AstNode[] = [];
        if (this.peek().kind !== 'RPAREN') {
          args.push(this.parseOr(depth + 1));
          while (this.peek().kind === 'COMMA') {
            this.consume();
            args.push(this.parseOr(depth + 1));
          }
        }
        if (this.peek().kind !== 'RPAREN') {
          throw new RuleSecurityError(`Expected ")" after arguments to ${fnName}()`);
        }
        this.consume();

        const arity = ALLOWED_FN_ARITY[fnName];
        if (args.length < arity.min || args.length > arity.max) {
          throw new RuleSecurityError(
            `Function "${fnName}" expects ${arity.min === arity.max ? arity.min : `${arity.min}-${arity.max}`} argument(s), got ${args.length}`,
          );
        }
        return { kind: 'call', fnName, args };
      }

      // Strictly enforce allowed variable names at parse time (blocks short-circuit bypasses)
      if (!this.allowedVariables.has(ident)) {
        throw new RuleSecurityError(`Variable "${ident}" is not in allowed_variables`);
      }
      return { kind: 'var', name: ident };
    }

    throw new RuleSecurityError(
      `Unexpected token "${tok.value || tok.kind}" at position ${tok.pos}`,
    );
  }
}

export class SafeRuleEvaluator {
  public static readonly MAX_EXPRESSION_LENGTH = 256;
  public static readonly MAX_AST_NODES = 64;
  public static readonly MAX_AST_DEPTH = 14;

  private readonly allowedVariables: ReadonlySet<string>;

  constructor(allowedVariables: ReadonlyArray<string> = EXTENDED_RULE_VARIABLES) {
    this.allowedVariables = new Set(allowedVariables);
  }

  public parse(expression: string): AstNode {
    if (typeof expression !== 'string' || !expression.trim()) {
      throw new RuleSecurityError('Rule expression must be a non-empty string');
    }
    if (expression.length > SafeRuleEvaluator.MAX_EXPRESSION_LENGTH) {
      throw new RuleSecurityError(
        `Rule expression exceeds maximum length (${SafeRuleEvaluator.MAX_EXPRESSION_LENGTH} chars)`,
      );
    }
    const tokens = tokenize(expression);
    const parser = new AstParser(
      tokens,
      this.allowedVariables,
      SafeRuleEvaluator.MAX_AST_NODES,
      SafeRuleEvaluator.MAX_AST_DEPTH,
    );
    return parser.parseExpression();
  }

  private evalNumber(node: AstNode, variables: Readonly<Record<string, number>>): number {
    const val = this.evalNode(node, variables);
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      throw new RuleSecurityError('Expected finite numeric operand in arithmetic or comparison');
    }
    return val;
  }

  private evalNode(
    node: AstNode,
    variables: Readonly<Record<string, number>>,
  ): number | boolean {
    switch (node.kind) {
      case 'number':
        return node.value;

      case 'bool':
        return node.value;

      case 'var': {
        if (!this.allowedVariables.has(node.name)) {
          throw new RuleSecurityError(`Variable "${node.name}" is not in allowed_variables`);
        }
        if (!(node.name in variables)) {
          throw new Error(`Missing variable "${node.name}" in evaluation context`);
        }
        const value = variables[node.name];
        if (!Number.isFinite(value)) {
          throw new Error(`Non-finite metric value for "${node.name}"`);
        }
        return value;
      }

      case 'unary': {
        if (node.op === 'not') {
          return !Boolean(this.evalNode(node.operand, variables));
        }
        const num = this.evalNumber(node.operand, variables);
        return node.op === '-' ? -num : +num;
      }

      case 'binary': {
        const left = this.evalNumber(node.left, variables);
        const right = this.evalNumber(node.right, variables);
        if (node.op === '/' && Math.abs(right) < 1e-12) {
          throw new RangeError('Division by zero in tolerance rule expression');
        }
        let result: number;
        if (node.op === '+') result = left + right;
        else if (node.op === '-') result = left - right;
        else if (node.op === '*') result = left * right;
        else result = left / right;

        if (!Number.isFinite(result)) {
          throw new RangeError('Arithmetic overflow in tolerance rule expression');
        }
        return result;
      }

      case 'boolop': {
        if (node.op === 'and') {
          return (
            Boolean(this.evalNode(node.left, variables)) &&
            Boolean(this.evalNode(node.right, variables))
          );
        }
        return (
          Boolean(this.evalNode(node.left, variables)) ||
          Boolean(this.evalNode(node.right, variables))
        );
      }

      case 'compare': {
        let leftVal = this.evalNumber(node.first, variables);
        for (let i = 0; i < node.ops.length; i++) {
          const rightVal = this.evalNumber(node.comparators[i], variables);
          const op = node.ops[i];
          const ok =
            op === '<'
              ? leftVal < rightVal
              : op === '<='
                ? leftVal <= rightVal
                : op === '>'
                  ? leftVal > rightVal
                  : op === '>='
                    ? leftVal >= rightVal
                    : op === '=='
                      ? leftVal === rightVal
                      : leftVal !== rightVal;
          if (!ok) {
            return false;
          }
          leftVal = rightVal;
        }
        return true;
      }

      case 'call': {
        const argVals = node.args.map((a) => this.evalNumber(a, variables));
        let out: number;
        switch (node.fnName) {
          case 'abs':
            out = Math.abs(argVals[0]);
            break;
          case 'sqrt':
            if (argVals[0] < 0) {
              throw new RangeError(`sqrt domain error for negative value: ${argVals[0]}`);
            }
            out = Math.sqrt(argVals[0]);
            break;
          case 'min':
            out = Math.min(...argVals);
            break;
          case 'max':
            out = Math.max(...argVals);
            break;
          case 'round': {
            const digits = argVals.length === 2 ? Math.trunc(argVals[1]) : 0;
            if (digits < -12 || digits > 12) {
              throw new RuleSecurityError(`round() precision out of bounds [-12, 12]: ${digits}`);
            }
            const factor = Math.pow(10, digits);
            out = Math.round(argVals[0] * factor) / factor;
            break;
          }
        }
        if (!Number.isFinite(out)) {
          throw new RangeError(`Non-finite output from ${node.fnName}()`);
        }
        return out;
      }
    }
  }

  public evaluateExpression(
    expression: string,
    variables: Readonly<Record<string, number>>,
  ): boolean {
    const ast = this.parse(expression);
    const outcome = this.evalNode(ast, variables);
    if (typeof outcome !== 'boolean') {
      throw new RuleSecurityError('Rule expression must evaluate to a boolean pass/fail result');
    }
    return outcome;
  }

  public evaluateRules(
    rules: ReadonlyArray<ToleranceRule>,
    variables: Readonly<Record<string, number>>,
  ): RuleEvaluationResult[] {
    return rules.map((rule) => ({
      ruleId: rule.ruleId,
      description: rule.description,
      passed: this.evaluateExpression(rule.expression, variables),
      severity: rule.severity,
      expression: rule.expression,
    }));
  }
}

export function buildDefaultToleranceRules(): readonly ToleranceRule[] {
  return [
    {
      ruleId: 'TOL_PLANARITY_MM',
      description: 'Bulkhead panel planarity RMSE must stay at or below 2.5 mm',
      expression: 'planarity_error_mm <= 2.5',
      severity: 'CRITICAL',
    },
    {
      ruleId: 'TOL_PROTRUSION_MM',
      description: 'Localized fastener or flange protrusion must stay under 10.0 mm',
      expression: 'max_protrusion_mm < 10.0',
      severity: 'CRITICAL',
    },
    {
      ruleId: 'TOL_TILT_DEG',
      description: 'Surface tilt relative to nominal normal must stay below 3.5 deg',
      expression: 'surface_tilt_deg < 3.5',
      severity: 'WARN',
    },
    {
      ruleId: 'TOL_THERMAL_DELTA',
      description: 'Thermal delta must stay within +/- 6.0 C of bay baseline',
      expression: 'abs(thermal_delta_c) <= 6.0',
      severity: 'CRITICAL',
    },
    {
      ruleId: 'TOL_DRIFT_ENVELOPE',
      description: '6-DoF pose drift must stay under 8.0 mm and 3.0 deg angular deviation',
      expression: 'pose_drift_mm < 8.0 and angular_drift_deg < 3.0',
      severity: 'WARN',
    },
    {
      ruleId: 'TOL_CLEARANCE_MM',
      description: 'Envelope clearance to adjacent hardware must remain at or above 25.0 mm',
      expression: 'clearance_mm >= 25.0',
      severity: 'CRITICAL',
    },
  ];
}
