import { useQuery } from "@tanstack/react-query";
import { useParams } from "react-router";
import { agoLabel, api, formatDate } from "../api";
import { Loaded, PageHead, Tag } from "../ui";

export function DocumentPage() {
  const { slug } = useParams();
  const query = useQuery({
    queryKey: ["document", slug],
    queryFn: () => api<{ title: string; content: string; updated_at: string }>(`/documents/${slug}`),
  });
  return (
    <Loaded query={query}>
      {(d) => (
        <>
          <PageHead
            title={d.title}
            lede={
              <>
                <Tag>Invented sample document</Tag> Last updated {formatDate(d.updated_at)}, {agoLabel(d.updated_at)}
              </>
            }
          />
          <article className="source document">
            <pre>{d.content}</pre>
          </article>
        </>
      )}
    </Loaded>
  );
}
