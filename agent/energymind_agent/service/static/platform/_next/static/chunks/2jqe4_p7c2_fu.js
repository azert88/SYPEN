(()=>{"use strict";(globalThis.TURBOPACK||(globalThis.TURBOPACK=[])).push(["object"==typeof document?document.currentScript:void 0,31067,a=>{function b(){return(b=Object.assign.bind()).apply(null,arguments)}a.s(["f",()=>b])},43216,a=>{let b,c;var d=a.i(31067),e=a.i(71645),f=a.i(90072),g=a.i(38408),h=f,i=f;let j=new i.VQ,k=new i.cE;class l extends i.Kx{constructor(){super(),this.isLineSegmentsGeometry=!0,this.type="LineSegmentsGeometry",this.setIndex([0,2,1,2,3,1,2,4,3,4,5,3,4,6,5,6,7,5]),this.setAttribute("position",new i.ki([-1,2,0,1,2,0,-1,1,0,1,1,0,-1,0,0,1,0,0,-1,-1,0,1,-1,0],3)),this.setAttribute("uv",new i.ki([-1,2,1,2,-1,1,1,1,-1,-1,1,-1,-1,-2,1,-2],2))}applyMatrix4(a){let b=this.attributes.instanceStart,c=this.attributes.instanceEnd;return void 0!==b&&(b.applyMatrix4(a),c.applyMatrix4(a),b.needsUpdate=!0),null!==this.boundingBox&&this.computeBoundingBox(),null!==this.boundingSphere&&this.computeBoundingSphere(),this}setPositions(a){let b;a instanceof Float32Array?b=a:Array.isArray(a)&&(b=new Float32Array(a));let c=new i.hC(b,6,1);return this.setAttribute("instanceStart",new i.Zq(c,3,0)),this.setAttribute("instanceEnd",new i.Zq(c,3,3)),this.computeBoundingBox(),this.computeBoundingSphere(),this}setColors(a,b=3){let c;a instanceof Float32Array?c=a:Array.isArray(a)&&(c=new Float32Array(a));let d=new i.hC(c,2*b,1);return this.setAttribute("instanceColorStart",new i.Zq(d,b,0)),this.setAttribute("instanceColorEnd",new i.Zq(d,b,b)),this}fromWireframeGeometry(a){return this.setPositions(a.attributes.position.array),this}fromEdgesGeometry(a){return this.setPositions(a.attributes.position.array),this}fromMesh(a){return this.fromWireframeGeometry(new i.nw(a.geometry)),this}fromLineSegments(a){let b=a.geometry;return this.setPositions(b.attributes.position.array),this}computeBoundingBox(){null===this.boundingBox&&(this.boundingBox=new i.VQ);let a=this.attributes.instanceStart,b=this.attributes.instanceEnd;void 0!==a&&void 0!==b&&(this.boundingBox.setFromBufferAttribute(a),j.setFromBufferAttribute(b),this.boundingBox.union(j))}computeBoundingSphere(){null===this.boundingSphere&&(this.boundingSphere=new i.L0),null===this.boundingBox&&this.computeBoundingBox();let a=this.attributes.instanceStart,b=this.attributes.instanceEnd;if(void 0!==a&&void 0!==b){let c=this.boundingSphere.center;this.boundingBox.getCenter(c);let d=0;for(let e=0,f=a.count;e<f;e++)k.fromBufferAttribute(a,e),d=Math.max(d,c.distanceToSquared(k)),k.fromBufferAttribute(b,e),d=Math.max(d,c.distanceToSquared(k));this.boundingSphere.radius=Math.sqrt(d),isNaN(this.boundingSphere.radius)&&console.error("THREE.LineSegmentsGeometry.computeBoundingSphere(): Computed radius is NaN. The instanced position data is likely to have NaN values.",this)}}toJSON(){}applyMatrix(a){return console.warn("THREE.LineSegmentsGeometry: applyMatrix() has been renamed to applyMatrix4()."),this.applyMatrix4(a)}}var m=f,n=a.i(8560);let o=parseInt(f.Tu.replace(/\D+/g,""));class p extends m.Zg{constructor(a){super({type:"LineMaterial",uniforms:m.SP.clone(m.SP.merge([n.O.common,n.O.fog,{worldUnits:{value:1},linewidth:{value:1},resolution:{value:new m.wq(1,1)},dashOffset:{value:0},dashScale:{value:1},dashSize:{value:1},gapSize:{value:1}}])),vertexShader:`
				#include <common>
				#include <fog_pars_vertex>
				#include <logdepthbuf_pars_vertex>
				#include <clipping_planes_pars_vertex>

				uniform float linewidth;
				uniform vec2 resolution;

				attribute vec3 instanceStart;
				attribute vec3 instanceEnd;

				#ifdef USE_COLOR
					#ifdef USE_LINE_COLOR_ALPHA
						varying vec4 vLineColor;
						attribute vec4 instanceColorStart;
						attribute vec4 instanceColorEnd;
					#else
						varying vec3 vLineColor;
						attribute vec3 instanceColorStart;
						attribute vec3 instanceColorEnd;
					#endif
				#endif

				#ifdef WORLD_UNITS

					varying vec4 worldPos;
					varying vec3 worldStart;
					varying vec3 worldEnd;

					#ifdef USE_DASH

						varying vec2 vUv;

					#endif

				#else

					varying vec2 vUv;

				#endif

				#ifdef USE_DASH

					uniform float dashScale;
					attribute float instanceDistanceStart;
					attribute float instanceDistanceEnd;
					varying float vLineDistance;

				#endif

				void trimSegment( const in vec4 start, inout vec4 end ) {

					// trim end segment so it terminates between the camera plane and the near plane

					// conservative estimate of the near plane
					float a = projectionMatrix[ 2 ][ 2 ]; // 3nd entry in 3th column
					float b = projectionMatrix[ 3 ][ 2 ]; // 3nd entry in 4th column
					float nearEstimate = - 0.5 * b / a;

					float alpha = ( nearEstimate - start.z ) / ( end.z - start.z );

					end.xyz = mix( start.xyz, end.xyz, alpha );

				}

				void main() {

					#ifdef USE_COLOR

						vLineColor = ( position.y < 0.5 ) ? instanceColorStart : instanceColorEnd;

					#endif

					#ifdef USE_DASH

						vLineDistance = ( position.y < 0.5 ) ? dashScale * instanceDistanceStart : dashScale * instanceDistanceEnd;
						vUv = uv;

					#endif

					float aspect = resolution.x / resolution.y;

					// camera space
					vec4 start = modelViewMatrix * vec4( instanceStart, 1.0 );
					vec4 end = modelViewMatrix * vec4( instanceEnd, 1.0 );

					#ifdef WORLD_UNITS

						worldStart = start.xyz;
						worldEnd = end.xyz;

					#else

						vUv = uv;

					#endif

					// special case for perspective projection, and segments that terminate either in, or behind, the camera plane
					// clearly the gpu firmware has a way of addressing this issue when projecting into ndc space
					// but we need to perform ndc-space calculations in the shader, so we must address this issue directly
					// perhaps there is a more elegant solution -- WestLangley

					bool perspective = ( projectionMatrix[ 2 ][ 3 ] == - 1.0 ); // 4th entry in the 3rd column

					if ( perspective ) {

						if ( start.z < 0.0 && end.z >= 0.0 ) {

							trimSegment( start, end );

						} else if ( end.z < 0.0 && start.z >= 0.0 ) {

							trimSegment( end, start );

						}

					}

					// clip space
					vec4 clipStart = projectionMatrix * start;
					vec4 clipEnd = projectionMatrix * end;

					// ndc space
					vec3 ndcStart = clipStart.xyz / clipStart.w;
					vec3 ndcEnd = clipEnd.xyz / clipEnd.w;

					// direction
					vec2 dir = ndcEnd.xy - ndcStart.xy;

					// account for clip-space aspect ratio
					dir.x *= aspect;
					dir = normalize( dir );

					#ifdef WORLD_UNITS

						// get the offset direction as perpendicular to the view vector
						vec3 worldDir = normalize( end.xyz - start.xyz );
						vec3 offset;
						if ( position.y < 0.5 ) {

							offset = normalize( cross( start.xyz, worldDir ) );

						} else {

							offset = normalize( cross( end.xyz, worldDir ) );

						}

						// sign flip
						if ( position.x < 0.0 ) offset *= - 1.0;

						float forwardOffset = dot( worldDir, vec3( 0.0, 0.0, 1.0 ) );

						// don't extend the line if we're rendering dashes because we
						// won't be rendering the endcaps
						#ifndef USE_DASH

							// extend the line bounds to encompass  endcaps
							start.xyz += - worldDir * linewidth * 0.5;
							end.xyz += worldDir * linewidth * 0.5;

							// shift the position of the quad so it hugs the forward edge of the line
							offset.xy -= dir * forwardOffset;
							offset.z += 0.5;

						#endif

						// endcaps
						if ( position.y > 1.0 || position.y < 0.0 ) {

							offset.xy += dir * 2.0 * forwardOffset;

						}

						// adjust for linewidth
						offset *= linewidth * 0.5;

						// set the world position
						worldPos = ( position.y < 0.5 ) ? start : end;
						worldPos.xyz += offset;

						// project the worldpos
						vec4 clip = projectionMatrix * worldPos;

						// shift the depth of the projected points so the line
						// segments overlap neatly
						vec3 clipPose = ( position.y < 0.5 ) ? ndcStart : ndcEnd;
						clip.z = clipPose.z * clip.w;

					#else

						vec2 offset = vec2( dir.y, - dir.x );
						// undo aspect ratio adjustment
						dir.x /= aspect;
						offset.x /= aspect;

						// sign flip
						if ( position.x < 0.0 ) offset *= - 1.0;

						// endcaps
						if ( position.y < 0.0 ) {

							offset += - dir;

						} else if ( position.y > 1.0 ) {

							offset += dir;

						}

						// adjust for linewidth
						offset *= linewidth;

						// adjust for clip-space to screen-space conversion // maybe resolution should be based on viewport ...
						offset /= resolution.y;

						// select end
						vec4 clip = ( position.y < 0.5 ) ? clipStart : clipEnd;

						// back to clip space
						offset *= clip.w;

						clip.xy += offset;

					#endif

					gl_Position = clip;

					vec4 mvPosition = ( position.y < 0.5 ) ? start : end; // this is an approximation

					#include <logdepthbuf_vertex>
					#include <clipping_planes_vertex>
					#include <fog_vertex>

				}
			`,fragmentShader:`
				uniform vec3 diffuse;
				uniform float opacity;
				uniform float linewidth;

				#ifdef USE_DASH

					uniform float dashOffset;
					uniform float dashSize;
					uniform float gapSize;

				#endif

				varying float vLineDistance;

				#ifdef WORLD_UNITS

					varying vec4 worldPos;
					varying vec3 worldStart;
					varying vec3 worldEnd;

					#ifdef USE_DASH

						varying vec2 vUv;

					#endif

				#else

					varying vec2 vUv;

				#endif

				#include <common>
				#include <fog_pars_fragment>
				#include <logdepthbuf_pars_fragment>
				#include <clipping_planes_pars_fragment>

				#ifdef USE_COLOR
					#ifdef USE_LINE_COLOR_ALPHA
						varying vec4 vLineColor;
					#else
						varying vec3 vLineColor;
					#endif
				#endif

				vec2 closestLineToLine(vec3 p1, vec3 p2, vec3 p3, vec3 p4) {

					float mua;
					float mub;

					vec3 p13 = p1 - p3;
					vec3 p43 = p4 - p3;

					vec3 p21 = p2 - p1;

					float d1343 = dot( p13, p43 );
					float d4321 = dot( p43, p21 );
					float d1321 = dot( p13, p21 );
					float d4343 = dot( p43, p43 );
					float d2121 = dot( p21, p21 );

					float denom = d2121 * d4343 - d4321 * d4321;

					float numer = d1343 * d4321 - d1321 * d4343;

					mua = numer / denom;
					mua = clamp( mua, 0.0, 1.0 );
					mub = ( d1343 + d4321 * ( mua ) ) / d4343;
					mub = clamp( mub, 0.0, 1.0 );

					return vec2( mua, mub );

				}

				void main() {

					#include <clipping_planes_fragment>

					#ifdef USE_DASH

						if ( vUv.y < - 1.0 || vUv.y > 1.0 ) discard; // discard endcaps

						if ( mod( vLineDistance + dashOffset, dashSize + gapSize ) > dashSize ) discard; // todo - FIX

					#endif

					float alpha = opacity;

					#ifdef WORLD_UNITS

						// Find the closest points on the view ray and the line segment
						vec3 rayEnd = normalize( worldPos.xyz ) * 1e5;
						vec3 lineDir = worldEnd - worldStart;
						vec2 params = closestLineToLine( worldStart, worldEnd, vec3( 0.0, 0.0, 0.0 ), rayEnd );

						vec3 p1 = worldStart + lineDir * params.x;
						vec3 p2 = rayEnd * params.y;
						vec3 delta = p1 - p2;
						float len = length( delta );
						float norm = len / linewidth;

						#ifndef USE_DASH

							#ifdef USE_ALPHA_TO_COVERAGE

								float dnorm = fwidth( norm );
								alpha = 1.0 - smoothstep( 0.5 - dnorm, 0.5 + dnorm, norm );

							#else

								if ( norm > 0.5 ) {

									discard;

								}

							#endif

						#endif

					#else

						#ifdef USE_ALPHA_TO_COVERAGE

							// artifacts appear on some hardware if a derivative is taken within a conditional
							float a = vUv.x;
							float b = ( vUv.y > 0.0 ) ? vUv.y - 1.0 : vUv.y + 1.0;
							float len2 = a * a + b * b;
							float dlen = fwidth( len2 );

							if ( abs( vUv.y ) > 1.0 ) {

								alpha = 1.0 - smoothstep( 1.0 - dlen, 1.0 + dlen, len2 );

							}

						#else

							if ( abs( vUv.y ) > 1.0 ) {

								float a = vUv.x;
								float b = ( vUv.y > 0.0 ) ? vUv.y - 1.0 : vUv.y + 1.0;
								float len2 = a * a + b * b;

								if ( len2 > 1.0 ) discard;

							}

						#endif

					#endif

					vec4 diffuseColor = vec4( diffuse, alpha );
					#ifdef USE_COLOR
						#ifdef USE_LINE_COLOR_ALPHA
							diffuseColor *= vLineColor;
						#else
							diffuseColor.rgb *= vLineColor;
						#endif
					#endif

					#include <logdepthbuf_fragment>

					gl_FragColor = diffuseColor;

					#include <tonemapping_fragment>
					#include <${o>=154?"colorspace_fragment":"encodings_fragment"}>
					#include <fog_fragment>
					#include <premultiplied_alpha_fragment>

				}
			`,clipping:!0}),this.isLineMaterial=!0,this.onBeforeCompile=function(){this.transparent?this.defines.USE_LINE_COLOR_ALPHA="1":delete this.defines.USE_LINE_COLOR_ALPHA},Object.defineProperties(this,{color:{enumerable:!0,get:function(){return this.uniforms.diffuse.value},set:function(a){this.uniforms.diffuse.value=a}},worldUnits:{enumerable:!0,get:function(){return"WORLD_UNITS"in this.defines},set:function(a){!0===a?this.defines.WORLD_UNITS="":delete this.defines.WORLD_UNITS}},linewidth:{enumerable:!0,get:function(){return this.uniforms.linewidth.value},set:function(a){this.uniforms.linewidth.value=a}},dashed:{enumerable:!0,get:function(){return"USE_DASH"in this.defines},set(a){!!a!="USE_DASH"in this.defines&&(this.needsUpdate=!0),!0===a?this.defines.USE_DASH="":delete this.defines.USE_DASH}},dashScale:{enumerable:!0,get:function(){return this.uniforms.dashScale.value},set:function(a){this.uniforms.dashScale.value=a}},dashSize:{enumerable:!0,get:function(){return this.uniforms.dashSize.value},set:function(a){this.uniforms.dashSize.value=a}},dashOffset:{enumerable:!0,get:function(){return this.uniforms.dashOffset.value},set:function(a){this.uniforms.dashOffset.value=a}},gapSize:{enumerable:!0,get:function(){return this.uniforms.gapSize.value},set:function(a){this.uniforms.gapSize.value=a}},opacity:{enumerable:!0,get:function(){return this.uniforms.opacity.value},set:function(a){this.uniforms.opacity.value=a}},resolution:{enumerable:!0,get:function(){return this.uniforms.resolution.value},set:function(a){this.uniforms.resolution.value.copy(a)}},alphaToCoverage:{enumerable:!0,get:function(){return"USE_ALPHA_TO_COVERAGE"in this.defines},set:function(a){!!a!="USE_ALPHA_TO_COVERAGE"in this.defines&&(this.needsUpdate=!0),!0===a?(this.defines.USE_ALPHA_TO_COVERAGE="",this.extensions.derivatives=!0):(delete this.defines.USE_ALPHA_TO_COVERAGE,this.extensions.derivatives=!1)}}}),this.setValues(a)}}let q=o>=125?"uv1":"uv2",r=new h.$i,s=new h.cE,t=new h.cE,u=new h.$i,v=new h.$i,w=new h.$i,x=new h.cE,y=new h.nd,z=new h._i,A=new h.cE,B=new h.VQ,C=new h.L0,D=new h.$i;function E(a,b,d){return D.set(0,0,-b,1).applyMatrix4(a.projectionMatrix),D.multiplyScalar(1/D.w),D.x=c/d.width,D.y=c/d.height,D.applyMatrix4(a.projectionMatrixInverse),D.multiplyScalar(1/D.w),Math.abs(Math.max(D.x,D.y))}class F extends h.kE{constructor(a=new l,b=new p({color:0xffffff*Math.random()})){super(a,b),this.isLineSegments2=!0,this.type="LineSegments2"}computeLineDistances(){let a=this.geometry,b=a.attributes.instanceStart,c=a.attributes.instanceEnd,d=new Float32Array(2*b.count);for(let a=0,e=0,f=b.count;a<f;a++,e+=2)s.fromBufferAttribute(b,a),t.fromBufferAttribute(c,a),d[e]=0===e?0:d[e-1],d[e+1]=d[e]+s.distanceTo(t);let e=new h.hC(d,2,1);return a.setAttribute("instanceDistanceStart",new h.Zq(e,1,0)),a.setAttribute("instanceDistanceEnd",new h.Zq(e,1,1)),this}raycast(a,d){let e,f,g=this.material.worldUnits,i=a.camera;null!==i||g||console.error('LineSegments2: "Raycaster.camera" needs to be set in order to raycast against LineSegments2 while worldUnits is set to false.');let j=void 0!==a.params.Line2&&a.params.Line2.threshold||0;b=a.ray;let k=this.matrixWorld,l=this.geometry,m=this.material;if(c=m.linewidth+j,null===l.boundingSphere&&l.computeBoundingSphere(),C.copy(l.boundingSphere).applyMatrix4(k),g)e=.5*c;else{let a=Math.max(i.near,C.distanceToPoint(b.origin));e=E(i,a,m.resolution)}if(C.radius+=e,!1!==b.intersectsSphere(C)){if(null===l.boundingBox&&l.computeBoundingBox(),B.copy(l.boundingBox).applyMatrix4(k),g)f=.5*c;else{let a=Math.max(i.near,B.distanceToPoint(b.origin));f=E(i,a,m.resolution)}B.expandByScalar(f),!1!==b.intersectsBox(B)&&(g?function(a,d){let e=a.matrixWorld,f=a.geometry,g=f.attributes.instanceStart,i=f.attributes.instanceEnd,j=Math.min(f.instanceCount,g.count);for(let f=0;f<j;f++){z.start.fromBufferAttribute(g,f),z.end.fromBufferAttribute(i,f),z.applyMatrix4(e);let j=new h.cE,k=new h.cE;b.distanceSqToSegment(z.start,z.end,k,j),k.distanceTo(j)<.5*c&&d.push({point:k,pointOnLine:j,distance:b.origin.distanceTo(k),object:a,face:null,faceIndex:f,uv:null,[q]:null})}}(this,d):function(a,d,e){let f=d.projectionMatrix,g=a.material.resolution,i=a.matrixWorld,j=a.geometry,k=j.attributes.instanceStart,l=j.attributes.instanceEnd,m=Math.min(j.instanceCount,k.count),n=-d.near;b.at(1,w),w.w=1,w.applyMatrix4(d.matrixWorldInverse),w.applyMatrix4(f),w.multiplyScalar(1/w.w),w.x*=g.x/2,w.y*=g.y/2,w.z=0,x.copy(w),y.multiplyMatrices(d.matrixWorldInverse,i);for(let d=0;d<m;d++){if(u.fromBufferAttribute(k,d),v.fromBufferAttribute(l,d),u.w=1,v.w=1,u.applyMatrix4(y),v.applyMatrix4(y),u.z>n&&v.z>n)continue;if(u.z>n){let a=u.z-v.z,b=(u.z-n)/a;u.lerp(v,b)}else if(v.z>n){let a=v.z-u.z,b=(v.z-n)/a;v.lerp(u,b)}u.applyMatrix4(f),v.applyMatrix4(f),u.multiplyScalar(1/u.w),v.multiplyScalar(1/v.w),u.x*=g.x/2,u.y*=g.y/2,v.x*=g.x/2,v.y*=g.y/2,z.start.copy(u),z.start.z=0,z.end.copy(v),z.end.z=0;let j=z.closestPointToPointParameter(x,!0);z.at(j,A);let m=h.rB.lerp(u.z,v.z,j),o=m>=-1&&m<=1,p=x.distanceTo(A)<.5*c;if(o&&p){z.start.fromBufferAttribute(k,d),z.end.fromBufferAttribute(l,d),z.start.applyMatrix4(i),z.end.applyMatrix4(i);let c=new h.cE,f=new h.cE;b.distanceSqToSegment(z.start,z.end,f,c),e.push({point:f,pointOnLine:c,distance:b.origin.distanceTo(f),object:a,face:null,faceIndex:d,uv:null,[q]:null})}}}(this,i,d))}}onBeforeRender(a){let b=this.material.uniforms;b&&b.resolution&&(a.getViewport(r),this.material.uniforms.resolution.value.set(r.z,r.w))}}class G extends l{constructor(){super(),this.isLineGeometry=!0,this.type="LineGeometry"}setPositions(a){let b=a.length-3,c=new Float32Array(2*b);for(let d=0;d<b;d+=3)c[2*d]=a[d],c[2*d+1]=a[d+1],c[2*d+2]=a[d+2],c[2*d+3]=a[d+3],c[2*d+4]=a[d+4],c[2*d+5]=a[d+5];return super.setPositions(c),this}setColors(a,b=3){let c=a.length-b,d=new Float32Array(2*c);if(3===b)for(let e=0;e<c;e+=b)d[2*e]=a[e],d[2*e+1]=a[e+1],d[2*e+2]=a[e+2],d[2*e+3]=a[e+3],d[2*e+4]=a[e+4],d[2*e+5]=a[e+5];else for(let e=0;e<c;e+=b)d[2*e]=a[e],d[2*e+1]=a[e+1],d[2*e+2]=a[e+2],d[2*e+3]=a[e+3],d[2*e+4]=a[e+4],d[2*e+5]=a[e+5],d[2*e+6]=a[e+6],d[2*e+7]=a[e+7];return super.setColors(d,b),this}fromLine(a){let b=a.geometry;return this.setPositions(b.attributes.position.array),this}}class H extends F{constructor(a=new G,b=new p({color:0xffffff*Math.random()})){super(a,b),this.isLine2=!0,this.type="Line2"}}let I=e.forwardRef(function({points:a,color:b=0xffffff,vertexColors:c,linewidth:h,lineWidth:i,segments:j,dashed:k,...m},n){var o,q;let r=(0,g.f)(a=>a.size),s=e.useMemo(()=>j?new F:new H,[j]),[t]=e.useState(()=>new p),u=(null==c||null==(o=c[0])?void 0:o.length)===4?4:3,v=e.useMemo(()=>{let d=j?new l:new G,e=a.map(a=>{let b=Array.isArray(a);return a instanceof f.cE||a instanceof f.$i?[a.x,a.y,a.z]:a instanceof f.wq?[a.x,a.y,0]:b&&3===a.length?[a[0],a[1],a[2]]:b&&2===a.length?[a[0],a[1],0]:a});if(d.setPositions(e.flat()),c){b=0xffffff;let a=c.map(a=>a instanceof f.Es?a.toArray():a);d.setColors(a.flat(),u)}return d},[a,j,c,u]);return e.useLayoutEffect(()=>{s.computeLineDistances()},[a,s]),e.useLayoutEffect(()=>{k?t.defines.USE_DASH="":delete t.defines.USE_DASH,t.needsUpdate=!0},[k,t]),e.useEffect(()=>()=>{v.dispose(),t.dispose()},[v]),e.createElement("primitive",(0,d.f)({object:s,ref:n},m),e.createElement("primitive",{object:v,attach:"geometry"}),e.createElement("primitive",(0,d.f)({object:t,attach:"material",color:b,vertexColors:!!c,resolution:[r.width,r.height],linewidth:null!=(q=null!=h?h:i)?q:1,dashed:k,transparent:4===u},m)))});a.s(["f",0,I],43216)},38408,a=>{var b=a.i(30353);a.s(["f",()=>b.D])},98903,a=>{var b=a.i(30353);a.s(["f",()=>b.F])},66936,(a,b,c)=>{function d(a,b){var c=a.length;for(a.push(b);0<c;){var d=c-1>>>1,e=a[d];if(0<g(e,b))a[d]=b,a[c]=e,c=d;else break}}function e(a){return 0===a.length?null:a[0]}function f(a){if(0===a.length)return null;var b=a[0],c=a.pop();if(c!==b){a[0]=c;for(var d=0,e=a.length,f=e>>>1;d<f;){var h=2*(d+1)-1,i=a[h],j=h+1,k=a[j];if(0>g(i,c))j<e&&0>g(k,i)?(a[d]=k,a[j]=c,d=j):(a[d]=i,a[h]=c,d=h);else if(j<e&&0>g(k,c))a[d]=k,a[j]=c,d=j;else break}}return b}function g(a,b){var c=a.sortIndex-b.sortIndex;return 0!==c?c:a.id-b.id}if(c.unstable_now=void 0,"object"==typeof performance&&"function"==typeof performance.now){var h,i=performance;c.unstable_now=function(){return i.now()}}else{var j=Date,k=j.now();c.unstable_now=function(){return j.now()-k}}var l=[],m=[],n=1,o=null,p=3,q=!1,r=!1,s=!1,t=!1,u="function"==typeof setTimeout?setTimeout:null,v="function"==typeof clearTimeout?clearTimeout:null,w="u">typeof setImmediate?setImmediate:null;function x(a){for(var b=e(m);null!==b;){if(null===b.callback)f(m);else if(b.startTime<=a)f(m),b.sortIndex=b.expirationTime,d(l,b);else break;b=e(m)}}function y(a){if(s=!1,x(a),!r)if(null!==e(l))r=!0,z||(z=!0,h());else{var b=e(m);null!==b&&H(y,b.startTime-a)}}var z=!1,A=-1,B=5,C=-1;function D(){return!!t||!(c.unstable_now()-C<B)}function E(){if(t=!1,z){var a=c.unstable_now();C=a;var b=!0;try{a:{r=!1,s&&(s=!1,v(A),A=-1),q=!0;var d=p;try{b:{for(x(a),o=e(l);null!==o&&!(o.expirationTime>a&&D());){var g=o.callback;if("function"==typeof g){o.callback=null,p=o.priorityLevel;var i=g(o.expirationTime<=a);if(a=c.unstable_now(),"function"==typeof i){o.callback=i,x(a),b=!0;break b}o===e(l)&&f(l),x(a)}else f(l);o=e(l)}if(null!==o)b=!0;else{var j=e(m);null!==j&&H(y,j.startTime-a),b=!1}}break a}finally{o=null,p=d,q=!1}}}finally{b?h():z=!1}}}if("function"==typeof w)h=function(){w(E)};else if("u">typeof MessageChannel){var F=new MessageChannel,G=F.port2;F.port1.onmessage=E,h=function(){G.postMessage(null)}}else h=function(){u(E,0)};function H(a,b){A=u(function(){a(c.unstable_now())},b)}c.unstable_IdlePriority=5,c.unstable_ImmediatePriority=1,c.unstable_LowPriority=4,c.unstable_NormalPriority=3,c.unstable_Profiling=null,c.unstable_UserBlockingPriority=2,c.unstable_cancelCallback=function(a){a.callback=null},c.unstable_forceFrameRate=function(a){0>a||125<a?console.error("forceFrameRate takes a positive int between 0 and 125, forcing frame rates higher than 125 fps is not supported"):B=0<a?Math.floor(1e3/a):5},c.unstable_getCurrentPriorityLevel=function(){return p},c.unstable_next=function(a){switch(p){case 1:case 2:case 3:var b=3;break;default:b=p}var c=p;p=b;try{return a()}finally{p=c}},c.unstable_requestPaint=function(){t=!0},c.unstable_runWithPriority=function(a,b){switch(a){case 1:case 2:case 3:case 4:case 5:break;default:a=3}var c=p;p=a;try{return b()}finally{p=c}},c.unstable_scheduleCallback=function(a,b,f){var g=c.unstable_now();switch(f="object"==typeof f&&null!==f&&"number"==typeof(f=f.delay)&&0<f?g+f:g,a){case 1:var i=-1;break;case 2:i=250;break;case 5:i=0x3fffffff;break;case 4:i=1e4;break;default:i=5e3}return i=f+i,a={id:n++,callback:b,priorityLevel:a,startTime:f,expirationTime:i,sortIndex:-1},f>g?(a.sortIndex=f,d(m,a),null===e(l)&&a===e(m)&&(s?(v(A),A=-1):s=!0,H(y,f-g))):(a.sortIndex=i,d(l,a),r||q||(r=!0,z||(z=!0,h()))),a},c.unstable_shouldYield=D,c.unstable_wrapCallback=function(a){var b=p;return function(){var c=p;p=b;try{return a.apply(this,arguments)}finally{p=c}}}},89499,(a,b,c)=>{b.exports=a.r(66936)},55838,(a,b,c)=>{var d=a.r(71645),e="function"==typeof Object.is?Object.is:function(a,b){return a===b&&(0!==a||1/a==1/b)||a!=a&&b!=b},f=d.useState,g=d.useEffect,h=d.useLayoutEffect,i=d.useDebugValue;function j(a){var b=a.getSnapshot;a=a.value;try{var c=b();return!e(a,c)}catch(a){return!0}}var k="u"<typeof window||void 0===window.document||void 0===window.document.createElement?function(a,b){return b()}:function(a,b){var c=b(),d=f({inst:{value:c,getSnapshot:b}}),e=d[0].inst,k=d[1];return h(function(){e.value=c,e.getSnapshot=b,j(e)&&k({inst:e})},[a,c,b]),g(function(){return j(e)&&k({inst:e}),a(function(){j(e)&&k({inst:e})})},[a]),i(c),c};c.useSyncExternalStore=void 0!==d.useSyncExternalStore?d.useSyncExternalStore:k},52822,(a,b,c)=>{var d=a.r(71645),e=a.r(2239),f="function"==typeof Object.is?Object.is:function(a,b){return a===b&&(0!==a||1/a==1/b)||a!=a&&b!=b},g=e.useSyncExternalStore,h=d.useRef,i=d.useEffect,j=d.useMemo,k=d.useDebugValue;c.useSyncExternalStoreWithSelector=function(a,b,c,d,e){var l=h(null);if(null===l.current){var m={hasValue:!1,value:null};l.current=m}else m=l.current;var n=g(a,(l=j(function(){function a(a){if(!i){if(i=!0,g=a,a=d(a),void 0!==e&&m.hasValue){var b=m.value;if(e(b,a))return h=b}return h=a}if(b=h,f(g,a))return b;var c=d(a);return void 0!==e&&e(b,c)?(g=a,b):(g=a,h=c)}var g,h,i=!1,j=void 0===c?null:c;return[function(){return a(b())},null===j?void 0:function(){return a(j())}]},[b,c,d,e]))[0],l[1]);return i(function(){m.hasValue=!0,m.value=n},[n]),k(n),n}},2239,(a,b,c)=>{b.exports=a.r(55838)},30224,(a,b,c)=>{b.exports=a.r(52822)},17911,73600,79341,a=>{var b=a.i(43476),c=a.i(98903),d=a.i(71645),e=a.i(90072);let f={land:"#e6d5b3",landSide:"#c4ab80",sea:"#cfe0ee",outline:"#9c8259",road:"#d6c7a8",ground:"#f1e8d6",wall:"#ffffff",roof:"#e8a98c",roofDark:"#c98363",panel:"#1f4fa8",panelFrame:"#aebbd0",door:"#1d5fd1",glass:"#9ec1f2",line:"#1d5fd1",pole:"#59677c",ok:"#2f9e6b",warn:"#f79009",danger:"#d92d20",flowIn:"#f5a524",flowOut:"#16a34a",trafo:"#123560"};a.s(["C",0,f,"d",0,{ok:"#e8dcc3",amber:"#fbd08a",red:"#f6a39b",off:"#dde2ea"}],73600),a.s(["f",0,function({routes:a,power:g,y:h,size:i=.85,per:j=5,reduced:k}){let l=(0,d.useRef)(null),m=(0,d.useRef)(new e.t),n=(0,d.useRef)({n:-1,phase:new Float32Array(0),sign:new Int8Array(0)}),o=(0,d.useMemo)(()=>new e.Es(f.flowIn),[]),p=(0,d.useMemo)(()=>new e.Es(f.flowOut),[]),q=a.length*j;return((0,c.f)((b,c)=>{let d=l.current;if(!d||!a.length)return;let e=g.current||{},f=n.current,i=m.current;f.n!==a.length&&(f.n=a.length,f.phase=new Float32Array(a.length),f.sign=new Int8Array(a.length).fill(2));let{phase:q,sign:r}=f;for(let b=0;b<a.length;b++){let f=a[b],g=e[f.key],l=null==g||.005>Math.abs(g)?0:g>0?1:-1;if(l!==r[b]){r[b]=l;for(let a=0;a<j;a++)d.setColorAt(b*j+a,l<0?p:o);d.instanceColor&&(d.instanceColor.needsUpdate=!0)}0===l||k||(q[b]=(q[b]+c*(5+9*Math.min(Math.abs(g),6)/6)/f.total)%1);for(let a=0;a<j;a++){let c=b*j+a;if(0===l){i.scale.setScalar(0),i.position.set(0,-50,0),i.updateMatrix(),d.setMatrixAt(c,i.matrix);continue}let e=(q[b]+a/j)%1;l<0&&(e=1-e);let g=e*f.total,k=1;for(;k<f.len.length-1&&f.len[k]<g;)k++;let m=f.path[k-1],n=f.path[k],o=f.len[k]-f.len[k-1]||1,p=(g-f.len[k-1])/o;i.position.set(m[0]+(n[0]-m[0])*p,h,m[1]+(n[1]-m[1])*p),i.scale.setScalar(1),i.updateMatrix(),d.setMatrixAt(c,i.matrix)}}d.instanceMatrix.needsUpdate=!0}),q)?(0,b.jsxs)("instancedMesh",{ref:l,args:[void 0,void 0,q],frustumCulled:!1,children:[(0,b.jsx)("sphereGeometry",{args:[i,10,8]}),(0,b.jsx)("meshBasicMaterial",{toneMapped:!1})]}):null}],17911),a.s(["f",0,function({pv:a,battery:c,tint:g="#f6dccd",ground:h=!0}){let i=(0,d.useMemo)(()=>{let a=new e.Ow;a.moveTo(-5.4,0),a.lineTo(0,3.6),a.lineTo(5.4,0),a.closePath();let b=new e.Jy(a,{depth:10.6,bevelEnabled:!1});return b.translate(0,0,-5.3),b},[]),j=Math.atan2(3.6,5.4);return(0,b.jsxs)("group",{children:[h&&(0,b.jsxs)("mesh",{position:[0,.05,0],rotation:[-Math.PI/2,0,0],children:[(0,b.jsx)("planeGeometry",{args:[24,20]}),(0,b.jsx)("meshStandardMaterial",{color:g,roughness:1})]}),(0,b.jsxs)("mesh",{position:[0,2.8,0],children:[(0,b.jsx)("boxGeometry",{args:[10,5.6,10]}),(0,b.jsx)("meshStandardMaterial",{color:f.wall,roughness:.9})]}),(0,b.jsx)("mesh",{geometry:i,position:[0,5.6,0],children:(0,b.jsx)("meshStandardMaterial",{color:f.roof,roughness:.85})}),a&&(0,b.jsxs)("mesh",{position:[2.7,7.42,0],rotation:[0,0,-j],children:[(0,b.jsx)("boxGeometry",{args:[4.9,.12,10]}),(0,b.jsx)("meshStandardMaterial",{color:f.panelFrame,roughness:.4,metalness:.6})]}),a&&[-3.2,0,3.2].map(a=>(0,b.jsxs)("mesh",{position:[2.78,7.5,a],rotation:[0,0,-j],children:[(0,b.jsx)("boxGeometry",{args:[4.4,.18,2.9]}),(0,b.jsx)("meshStandardMaterial",{color:f.panel,emissive:f.panel,emissiveIntensity:.35,roughness:.25,metalness:.45})]},a)),(0,b.jsxs)("mesh",{position:[0,1.4,5.05],children:[(0,b.jsx)("boxGeometry",{args:[1.5,2.8,.15]}),(0,b.jsx)("meshStandardMaterial",{color:f.door})]}),[-3.3,3.3].map(a=>(0,b.jsxs)("mesh",{position:[a,3,5.05],children:[(0,b.jsx)("boxGeometry",{args:[1.8,1.6,.12]}),(0,b.jsx)("meshStandardMaterial",{color:f.glass})]},a)),c&&(0,b.jsxs)("group",{position:[8.2,0,1.5],children:[(0,b.jsxs)("mesh",{position:[0,1.4,0],children:[(0,b.jsx)("boxGeometry",{args:[2.2,2.8,1.4]}),(0,b.jsx)("meshStandardMaterial",{color:"#e8edf5",roughness:.6})]}),(0,b.jsxs)("mesh",{position:[0,2.2,.72],children:[(0,b.jsx)("boxGeometry",{args:[.9,.18,.05]}),(0,b.jsx)("meshStandardMaterial",{color:f.flowOut,emissive:f.flowOut,emissiveIntensity:.7})]})]}),(0,b.jsxs)("mesh",{position:[-4.2,1.6,5.15],children:[(0,b.jsx)("boxGeometry",{args:[.9,1.2,.35]}),(0,b.jsx)("meshStandardMaterial",{color:"#59677c"})]})]})}],79341)}]);})()