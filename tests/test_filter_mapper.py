import unittest

from src.domain.graphql.request import GraphQLQueryGenerator, LogicalFilter
from src.domain.langchain import schema as S
from src.executors.mapping.filter_mapper import to_gql_filter


class FilterMapperTests(unittest.TestCase):
    def test_a_yes_no_filter_reaches_the_query(self) -> None:
        node = S.AndFilter(and_=[S.SexFilter(value="FEMALE"), S.BooleanFilter(boolean_type="thrombectomy", value=True)])
        mapped = to_gql_filter(node)
        self.assertIsInstance(mapped, LogicalFilter)
        self.assertEqual(len(mapped.children), 2)  # type: ignore[union-attr]
        query = " ".join(GraphQLQueryGenerator._generate_filter(mapped).split())  # type: ignore[arg-type]
        self.assertIn("booleanCaseFilter: { property: THROMBECTOMY, value: true }", query)


if __name__ == "__main__":
    unittest.main()
